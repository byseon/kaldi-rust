//! Breadth-first composition of a word graph with Kaldi's inverse context FST.
//! Index the serialized LG once and emit CLG in state order, avoiding two
//! simultaneous mutable multi-million-state graphs.
use super::invalid;
use crate::fst_tools::{detached_tables, load_vector, save_vector, Symbols, VECTOR_HEADER};
use pyo3::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Write;

const HEADER: usize = 66;
const FLUSH: i32 = -1;

fn word(data: &[u8]) -> i32 {
    i32::from_le_bytes(data[..4].try_into().unwrap())
}
fn wide(data: &[u8]) -> i64 {
    i64::from_le_bytes(data[..8].try_into().unwrap())
}

struct VectorView<'a> {
    data: &'a [u8],
    start: Option<u32>,
    offsets: Vec<usize>,
}
impl<'a> VectorView<'a> {
    fn read(data: &'a [u8]) -> PyResult<Self> {
        if data.len() < HEADER || !data.starts_with(VECTOR_HEADER) {
            return Err(invalid("expected a standard vector FST"));
        }
        let n = usize::try_from(wide(&data[50..])).map_err(invalid)?;
        if n > (data.len() - HEADER) / 12 || n >= i32::MAX as usize {
            return Err(invalid("invalid state count"));
        }
        let start = match wide(&data[42..]) {
            -1 => None,
            x if x >= 0 && x < n as i64 => Some(x as u32),
            _ => return Err(invalid("invalid start state")),
        };
        let mut offsets = Vec::with_capacity(n + 1);
        let mut pos = HEADER;
        for _ in 0..n {
            offsets.push(pos);
            let state = data
                .get(pos..pos + 12)
                .ok_or_else(|| invalid("missing FST state"))?;
            let arcs = usize::try_from(wide(&state[4..])).map_err(invalid)?;
            pos += 12;
            if arcs > (data.len() - pos) / 16 {
                return Err(invalid("truncated FST arcs"));
            }
            pos += arcs * 16;
        }
        if pos != data.len() {
            return Err(invalid("trailing bytes after FST"));
        }
        offsets.push(pos);
        Ok(Self {
            data,
            start,
            offsets,
        })
    }
    fn state(&self, state: u32) -> (f32, &[u8]) {
        let i = state as usize;
        if i + 1 == self.offsets.len() {
            return (0., &[]);
        } // subsequential superfinal
        let data = &self.data[self.offsets[i]..self.offsets[i + 1]];
        (
            f32::from_le_bytes(data[..4].try_into().unwrap()),
            &data[12..],
        )
    }
}

pub(super) struct Labels {
    index: HashMap<Vec<i32>, u32>,
    encoded: Vec<u8>,
    binary: bool,
    pub(super) disambig: Vec<u32>,
}
impl Labels {
    fn new(binary: bool) -> Self {
        Self {
            index: HashMap::new(),
            encoded: Vec::new(),
            binary,
            disambig: Vec::new(),
        }
    }
    fn get(&mut self, window: &[i32]) -> u32 {
        if let Some(&id) = self.index.get(window) {
            return id;
        }
        let id = self.index.len() as u32;
        self.index.insert(window.to_vec(), id);
        if let [x] = window {
            if *x <= 0 {
                self.disambig.push(id);
            }
        }
        if self.binary {
            self.encoded.push(4);
            self.encoded
                .extend_from_slice(&(window.len() as i32).to_le_bytes());
            for value in window {
                self.encoded.extend_from_slice(&value.to_le_bytes());
            }
        } else {
            self.encoded.extend_from_slice(b"[ ");
            for value in window {
                write!(self.encoded, "{value} ").unwrap();
            }
            self.encoded.extend_from_slice(b"]\n");
        }
        id
    }
    pub(super) fn finish(self) -> (Vec<u8>, Vec<u32>) {
        let n = self.index.len() as i32;
        let mut data = if self.binary {
            let mut header = b"\0B\x04".to_vec();
            header.extend_from_slice(&n.to_le_bytes());
            header
        } else {
            format!("{n} ").into_bytes()
        };
        data.extend(self.encoded);
        (data, self.disambig)
    }
}

struct Context {
    central: usize,
    nonterm: Option<i32>,
    right: bool,
    pseudo: u32,
    disambig: HashSet<i32>,
    labels: Labels,
    histories: Vec<Vec<i32>>,
    ids: HashMap<Vec<i32>, u32>,
    transitions: HashMap<(u32, i32), (u32, u32)>,
}
impl Context {
    // Grammar-FST left context encodes enter, leave and reenter transitions
    // with a pair [-nonterminal, left-phone]. State zero is sentence start.
    fn grammar_step(&mut self, s: i32, phone: i32, offset: i32) -> Option<(u32, u32)> {
        let ordinary = phone < offset && !self.disambig.contains(&phone);
        let previous = if s == 0 { offset } else { s };
        let (next, output) = if s < offset {
            if ordinary {
                (phone, self.labels.get(&[s, phone]))
            } else if self.disambig.contains(&phone) {
                (s, self.labels.get(&[-phone]))
            } else if phone == offset + 1 && s == 0 {
                (phone, 0)
            } else if phone == offset + 2 || phone >= offset + 4 {
                (phone.min(offset + 4), self.labels.get(&[-phone, previous]))
            } else {
                return None;
            }
        } else if (s == offset + 1 || s == offset + 4) && (ordinary || phone == offset) {
            let marker = if s == offset + 1 { s } else { offset + 3 };
            (
                if phone == offset { 0 } else { phone },
                self.labels.get(&[-marker, phone]),
            )
        } else {
            return None;
        };
        Some((next as u32, output))
    }
    fn can_finish(&self, history: u32) -> bool {
        if let Some(offset) = self.nonterm {
            let state = history as i32;
            state < offset || state == offset + 2
        } else {
            !self.right || self.histories[history as usize][self.central] == FLUSH
        }
    }
    fn step(&mut self, hist: u32, phone: i32) -> Option<(u32, u32)> {
        if phone == 0 {
            return Some((hist, 0));
        }
        if let Some(&result) = self.transitions.get(&(hist, phone)) {
            return Some(result);
        }
        let result = if let Some(offset) = self.nonterm {
            self.grammar_step(hist as i32, phone, offset)?
        } else if self.disambig.contains(&phone) {
            (hist, self.labels.get(&[-phone]))
        } else {
            let history = &self.histories[hist as usize];
            if (phone == FLUSH && (!self.right || history[self.central] == FLUSH))
                || (phone != FLUSH && history.last() == Some(&FLUSH))
            {
                return None;
            }
            let mut window = history.clone();
            window.push(phone);
            let next = if let Some(&id) = self.ids.get(&window[1..]) {
                id
            } else {
                let id = self.histories.len() as u32;
                self.histories.push(window[1..].to_vec());
                self.ids.insert(window[1..].to_vec(), id);
                id
            };
            let label = if window[self.central] == 0 {
                self.pseudo
            } else {
                for p in &mut window[self.central + 1..] {
                    if *p == FLUSH {
                        *p = 0;
                    }
                }
                self.labels.get(&window)
            };
            (next, label)
        };
        self.transitions.insert((hist, phone), result);
        Some(result)
    }
}

pub(super) fn compose(
    data: &[u8],
    disambig: Vec<i32>,
    width: usize,
    central: usize,
    binary: bool,
    nonterm: i32,
) -> PyResult<(Vec<u8>, Labels)> {
    if central >= width || width > i32::MAX as usize || disambig.iter().any(|&p| p <= 0) {
        return Err(invalid("invalid context dimensions or disambiguation IDs"));
    }
    let nonterm = (nonterm >= 0).then_some(nonterm);
    if let Some(offset) = nonterm {
        if (width, central) != (2, 1)
            || offset == 0
            || offset > i32::MAX - 4
            || disambig.iter().any(|&x| x >= offset && x <= offset + 3)
        {
            return Err(invalid(
                "grammar-FST requires left-biphone context and distinct nonterminal labels",
            ));
        }
    }
    let bare = if data.starts_with(VECTOR_HEADER) {
        detached_tables(data)?.0
    } else {
        let (fst, _) = load_vector(data)?;
        Cow::Owned(save_vector(&fst, Symbols::default())?)
    };
    let input = VectorView::read(&bare)?;
    let right = central + 1 < width;
    let mut labels = Labels::new(binary);
    labels.get(&[]);
    let pseudo = if right && !disambig.is_empty() {
        labels.get(&[0])
    } else {
        0
    };
    let initial = vec![0; width - 1];
    let mut ctx = Context {
        central,
        nonterm,
        right,
        pseudo,
        disambig: disambig.into_iter().collect(),
        labels,
        histories: vec![initial.clone()],
        ids: HashMap::from([(initial, 0)]),
        transitions: HashMap::new(),
    };
    let mut output = bare[..HEADER].to_vec();
    output[30..34].copy_from_slice(&0u32.to_le_bytes());
    output[34..42].copy_from_slice(&3u64.to_le_bytes()); // Expanded | Mutable; remaining properties unknown
    output[42..50].copy_from_slice(&(if input.start.is_some() { 0i64 } else { -1 }).to_le_bytes());
    output[50..66].fill(0);
    let Some(start) = input.start else {
        return Ok((output, ctx.labels));
    };
    let superfinal = (input.offsets.len() - 1) as u32;
    let mut queue = vec![(0, start)];
    let mut seen = HashMap::from([((0, start), 0u32)]);
    let mut cursor = 0;
    while let Some(&(hist, state)) = queue.get(cursor) {
        cursor += 1;
        let (final_cost, arcs) = input.state(state);
        let can_finish = ctx.can_finish(hist);
        output.extend_from_slice(
            &(if can_finish {
                final_cost
            } else {
                f32::INFINITY
            })
            .to_le_bytes(),
        );
        let count_at = output.len();
        output.extend_from_slice(&0i64.to_le_bytes());
        let mut emit = |phone, olabel: i32, cost: [u8; 4], dest: u32| {
            if let Some((next_hist, ilabel)) = ctx.step(hist, phone) {
                let key = (next_hist, dest);
                let dst = *seen.entry(key).or_insert_with(|| {
                    let id = queue.len() as u32;
                    queue.push(key);
                    id
                });
                output.extend_from_slice(&ilabel.to_le_bytes());
                output.extend_from_slice(&olabel.to_le_bytes());
                output.extend_from_slice(&cost);
                output.extend_from_slice(&dst.to_le_bytes());
            }
        };
        for arc in arcs.chunks_exact(16) {
            let phone = word(arc);
            let dest = word(&arc[12..]) as u32;
            if phone < 0 || dest >= superfinal {
                return Err(invalid("invalid input label or destination in FST"));
            }
            emit(phone, word(&arc[4..]), arc[8..12].try_into().unwrap(), dest);
        }
        if right && final_cost != f32::INFINITY {
            emit(FLUSH, 0, final_cost.to_le_bytes(), superfinal);
        }
        let count = ((output.len() - count_at - 8) / 16) as i64;
        output[count_at..count_at + 8].copy_from_slice(&count.to_le_bytes());
    }
    output[50..58].copy_from_slice(&(queue.len() as i64).to_le_bytes());
    Ok((output, ctx.labels))
}
