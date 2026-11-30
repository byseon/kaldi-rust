//! Binary Kaldi topology, transition tuples, and ContextDependency event maps.
use crate::gmm::BinaryModel;
use pyo3::{exceptions::PyValueError, prelude::*};

pub(super) fn invalid(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn integers(reader: &mut BinaryModel<'_>) -> PyResult<Vec<i32>> {
    let size = reader
        .size()?
        .checked_mul(4)
        .ok_or_else(|| invalid("integer vector overflow"))?;
    Ok(reader
        .take(size)?
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

#[derive(PartialEq)]
pub(crate) struct HmmState {
    pub forward: i32,
    pub looping: i32,
    pub arcs: Vec<(usize, f32)>,
}

pub(crate) struct Topology {
    pub phone_entry: Vec<i32>,
    pub entries: Vec<Vec<HmmState>>,
    pub tuples: Vec<(usize, usize, usize, usize)>,
}

impl Topology {
    pub(crate) fn read_topology(r: &mut BinaryModel<'_>) -> PyResult<Self> {
        r.expect(b"<Topology> ")?;
        integers(r)?; // Sorted list of phones; direct lookup is in the next vector.
        let phone_entry = integers(r)?;
        let count = r.integer()?;
        let separate = count == -1;
        let count = if separate {
            r.size()?
        } else {
            usize::try_from(count).map_err(invalid)?
        };
        let mut entries = Vec::new();
        for _ in 0..count {
            let mut states = Vec::new();
            for _ in 0..r.size()? {
                let forward = r.integer()?;
                let looping = if separate { r.integer()? } else { forward };
                let mut arcs = Vec::new();
                for _ in 0..r.size()? {
                    let dest = r.size()?;
                    let p = r.scalar()? as f32;
                    if !p.is_finite() || p <= 0.0 {
                        return Err(invalid("invalid topology transition probability"));
                    }
                    arcs.push((dest, p));
                }
                states.push(HmmState {
                    forward,
                    looping,
                    arcs,
                });
            }
            if states.is_empty()
                || states
                    .iter()
                    .flat_map(|s| &s.arcs)
                    .any(|(d, _)| *d >= states.len())
            {
                return Err(invalid("empty topology or invalid destination"));
            }
            entries.push(states);
        }
        r.expect(b"</Topology> ")?;
        Ok(Self {
            phone_entry,
            entries,
            tuples: Vec::new(),
        })
    }

    pub(crate) fn read<'a>(r: &mut BinaryModel<'a>) -> PyResult<(Self, Vec<f64>, &'a [u8])> {
        r.expect(b"<TransitionModel> ")?;
        let mut topology = Self::read_topology(r)?;
        let triples = r.0.starts_with(b"<Triples> ");
        r.expect(if triples { b"<Triples> " } else { b"<Tuples> " })?;
        let mut tuples = Vec::new();
        for _ in 0..r.size()? {
            let (phone, state, forward) = (r.size()?, r.size()?, r.size()?);
            let looping = if triples { forward } else { r.size()? };
            tuples.push((phone, state, forward, looping));
        }
        r.expect(if triples {
            b"</Triples> "
        } else {
            b"</Tuples> "
        })?;
        r.expect(b"<LogProbs> ")?;
        let start = r.0;
        let probs = r.dense(false)?.remove(0);
        let object = &start[..start.len() - r.0.len()];
        r.expect(b"</LogProbs> </TransitionModel> ")?;
        topology.tuples = tuples;
        Ok((topology, probs, object))
    }

    pub(crate) fn entry(&self, phone: usize) -> PyResult<&[HmmState]> {
        self.phone_entry
            .get(phone)
            .and_then(|&id| usize::try_from(id).ok())
            .and_then(|id| self.entries.get(id))
            .map(Vec::as_slice)
            .ok_or_else(|| invalid(format!("no topology for phone {phone}")))
    }
}

pub(crate) enum Event {
    Empty,
    Leaf(usize),
    Table(i32, Vec<Event>),
    Split(i32, Vec<i32>, Box<(Event, Event)>),
}

impl Event {
    pub(crate) fn write(&self, out: &mut crate::mono::Output) {
        match self {
            Self::Empty => out.token("NULL"),
            Self::Leaf(id) => {
                out.token("CE");
                out.int(*id as i32);
            }
            Self::Table(key, children) => {
                out.token("TE");
                out.int(*key);
                out.uint(children.len() as u32);
                out.token("(");
                for child in children {
                    child.write(out);
                }
                out.token(")");
            }
            Self::Split(key, yes, pair) => {
                out.token("SE");
                out.int(*key);
                out.integer_vector(yes);
                out.token("{");
                pair.0.write(out);
                pair.1.write(out);
                out.token("}");
            }
        }
    }

    pub(crate) fn read(r: &mut BinaryModel<'_>) -> PyResult<Self> {
        if r.0.starts_with(b"CE ") {
            r.expect(b"CE ")?;
            Ok(Self::Leaf(r.size()?))
        } else if r.0.starts_with(b"TE ") {
            r.expect(b"TE ")?;
            let key = r.integer()?;
            r.expect(&[252])?;
            let size = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
            r.expect(b"( ")?;
            let mut children = Vec::new();
            for _ in 0..size {
                children.push(Self::read(r)?);
            }
            r.expect(b") ")?;
            Ok(Self::Table(key, children))
        } else if r.0.starts_with(b"SE ") {
            r.expect(b"SE ")?;
            let key = r.integer()?;
            let yes = integers(r)?;
            r.expect(b"{ ")?;
            let pair = (Self::read(r)?, Self::read(r)?);
            r.expect(b"} ")?;
            Ok(Self::Split(key, yes, Box::new(pair)))
        } else {
            r.expect(b"NULL ")?;
            Ok(Self::Empty)
        }
    }

    fn collect(&self, event: &[(i32, i32)], results: &mut Vec<usize>) {
        let value = |key| event.iter().find(|(k, _)| *k == key).map(|&(_, v)| v);
        match self {
            Self::Empty => {}
            Self::Leaf(pdf) => results.push(*pdf),
            Self::Table(key, children) => match value(*key) {
                Some(v) => {
                    if let Some(child) = children.get(v as usize) {
                        child.collect(event, results);
                    }
                }
                None => {
                    for child in children {
                        child.collect(event, results);
                    }
                }
            },
            Self::Split(key, yes, pair) => match value(*key) {
                Some(v) => (if yes.binary_search(&v).is_ok() {
                    &pair.0
                } else {
                    &pair.1
                })
                .collect(event, results),
                None => {
                    pair.0.collect(event, results);
                    pair.1.collect(event, results);
                }
            },
        }
    }

    fn pdf(&self, value: &impl Fn(i32) -> Option<i32>) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::Leaf(id) => Some(*id),
            Self::Table(key, children) => children.get(value(*key)? as usize)?.pdf(value),
            Self::Split(key, yes, pair) => (if yes.binary_search(&value(*key)?).is_ok() {
                &pair.0
            } else {
                &pair.1
            })
            .pdf(value),
        }
    }
}

// Text EventMap tokens follow the same prefix traversal as the binary representation.
struct TreeTokens<'a>(std::iter::Peekable<std::str::SplitWhitespace<'a>>);

impl<'a> TreeTokens<'a> {
    fn next(&mut self) -> PyResult<&'a str> {
        self.0
            .next()
            .ok_or_else(|| invalid("truncated context-dependency tree"))
    }

    fn expect(&mut self, value: &str) -> PyResult<()> {
        let token = self.next()?;
        if token != value {
            return Err(invalid(format!("expected {value}, found {token}")));
        }
        Ok(())
    }

    fn event(&mut self) -> PyResult<Event> {
        match self.next()? {
            "NULL" => Ok(Event::Empty),
            "CE" => Ok(Event::Leaf(
                self.next()?.parse::<u32>().map_err(invalid)? as usize
            )),
            "TE" => {
                let key = self.next()?.parse().map_err(invalid)?;
                let n = self.next()?.parse::<u32>().map_err(invalid)?;
                self.expect("(")?;
                let mut children = Vec::new();
                for _ in 0..n {
                    children.push(self.event()?);
                }
                self.expect(")")?;
                Ok(Event::Table(key, children))
            }
            "SE" => {
                let key = self.next()?.parse().map_err(invalid)?;
                self.expect("[")?;
                let mut yes = Vec::new();
                while self.0.peek() != Some(&"]") {
                    yes.push(self.next()?.parse().map_err(invalid)?);
                }
                self.expect("]")?;
                self.expect("{")?;
                let pair = (self.event()?, self.event()?);
                self.expect("}")?;
                yes.sort_unstable();
                yes.dedup();
                Ok(Event::Split(key, yes, Box::new(pair)))
            }
            tag => Err(invalid(format!("unknown event map tag {tag:?}"))),
        }
    }
}

pub(super) struct Tree {
    pub width: usize,
    pub central: usize,
    root: Event,
}
impl Tree {
    pub fn read(data: &[u8]) -> PyResult<Self> {
        if !data.starts_with(b"\0B") {
            let text = std::str::from_utf8(data).map_err(invalid)?;
            let mut r = TreeTokens(text.split_whitespace().peekable());
            r.expect("ContextDependency")?;
            let width = r.next()?.parse::<u32>().map_err(invalid)? as usize;
            let central = r.next()?.parse::<u32>().map_err(invalid)? as usize;
            if central >= width {
                return Err(invalid("invalid central context position"));
            }
            if r.0.peek() == Some(&"ToLength") {
                r.next()?;
                r.event()?;
            }
            r.expect("ToPdf")?;
            let root = r.event()?;
            r.expect("EndContextDependency")?;
            return Ok(Self {
                width,
                central,
                root,
            });
        }
        let mut r = BinaryModel(data);
        r.expect(b"\0BContextDependency ")?;
        let width = r.size()?;
        let central = r.size()?;
        if central >= width {
            return Err(invalid("invalid central context position"));
        }
        if r.0.starts_with(b"ToLength ") {
            r.expect(b"ToLength ")?;
            Event::read(&mut r)?;
        }
        r.expect(b"ToPdf ")?;
        let root = Event::read(&mut r)?;
        r.expect(b"EndContextDependency ")?;
        Ok(Self {
            width,
            central,
            root,
        })
    }
    pub(crate) fn encode(&self, binary: bool) -> Vec<u8> {
        let mut out = crate::mono::Output::new(binary);
        out.token("ContextDependency");
        out.int(self.width as i32);
        out.int(self.central as i32);
        out.token("ToPdf");
        self.root.write(&mut out);
        out.token("EndContextDependency");
        if !binary {
            out.bytes.push(b'\n');
        }
        out.bytes
    }
    pub(crate) fn map_event(&self, event: &[(i32, i32)]) -> PyResult<usize> {
        self.root
            .pdf(&|key| {
                event
                    .binary_search_by_key(&key, |&(k, _)| k)
                    .ok()
                    .map(|i| event[i].1)
            })
            .ok_or_else(|| invalid(format!("tree cannot map stats event {event:?}")))
    }
    /// All leaves whose questions are consistent with a partial event.
    pub(crate) fn possible_pdfs(&self, event: &[(i32, i32)]) -> Vec<usize> {
        let mut results = Vec::new();
        self.root.collect(event, &mut results);
        results.sort_unstable();
        results.dedup();
        results
    }
    pub fn pdf(&self, ctx: &[u32], class: i32) -> PyResult<usize> {
        self.root
            .pdf(&|key| {
                if key == -1 {
                    Some(class)
                } else {
                    ctx.get(key as usize).map(|&v| v as i32)
                }
            })
            .ok_or_else(|| invalid(format!("tree has no pdf for {ctx:?}, pdf class {class}")))
    }
}
