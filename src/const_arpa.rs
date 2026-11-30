//! Kaldi ConstArpaLm construction. Each n-gram is held once in a sorted
//! per-order array. Write packed states directly to the output stream.
use crate::arpa::{read_input, read_ngrams, NGram};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io::{self, BufRead, BufWriter, Write};
use std::ops::Range;
use std::path::Path;

fn invalid(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

struct Record {
    parent: u32,
    word: u32,
    logprob: f32,
    backoff: f32,
}

#[derive(Default)]
struct Level {
    records: Vec<Record>,
    // Offsets into the following order, indexed by this record's position.
    child_starts: Vec<u32>,
}

impl Level {
    fn children(&self, index: usize) -> Range<usize> {
        if self.child_starts.is_empty() {
            0..0
        } else {
            self.child_starts[index] as usize..self.child_starts[index + 1] as usize
        }
    }
}

#[derive(Default)]
struct Builder {
    levels: Vec<Level>,
    sealed: usize,
    last_prefix: Vec<u32>,
    last_parent: u32,
}

impl Builder {
    fn seal(&mut self, depth: usize) -> PyResult<()> {
        while self.sealed < depth {
            let current = self.sealed;
            let (lower, remaining) = self.levels.split_at_mut(current);
            let needs_history = remaining.len() > 1 || current == 0;
            let level = &mut remaining[0];
            level.records.sort_unstable_by_key(|r| (r.parent, r.word));
            if needs_history
                && level
                    .records
                    .windows(2)
                    .any(|w| (w[0].parent, w[0].word) == (w[1].parent, w[1].word))
            {
                return Err(invalid("duplicate n-gram history"));
            }
            if let Some(prev) = lower.last_mut() {
                let mut cursor = 0;
                let mut starts = Vec::with_capacity(prev.records.len() + 1);
                for i in 0..prev.records.len() {
                    starts.push(cursor as u32);
                    while cursor < level.records.len() && level.records[cursor].parent as usize == i
                    {
                        cursor += 1;
                    }
                }
                starts.push(cursor as u32);
                prev.child_starts = starts;
            }
            self.sealed += 1;
            self.last_prefix.clear();
        }
        Ok(())
    }

    fn push(&mut self, ng: NGram<'_>) -> PyResult<()> {
        let depth = ng.order - 1;
        if self.levels.is_empty() {
            for _ in ng.counts {
                self.levels.push(Level::default());
            }
        }
        self.seal(depth)?;
        let (&word, prefix) = ng.words.split_last().unwrap();
        let parent = if prefix.is_empty() {
            0
        } else if prefix == self.last_prefix {
            self.last_parent
        } else {
            let mut parent = 0;
            for (i, &w) in prefix.iter().enumerate() {
                let level = &self.levels[i];
                let range = if i == 0 {
                    0..level.records.len()
                } else {
                    self.levels[i - 1].children(parent as usize)
                };
                let offset = level.records[range.clone()]
                    .binary_search_by_key(&w, |r| r.word)
                    .map_err(|_| {
                        invalid(format!("n-gram at line {} has no parent history", ng.line))
                    })?;
                parent = (range.start + offset) as u32;
            }
            self.last_prefix.clear();
            self.last_prefix.extend_from_slice(prefix);
            self.last_parent = parent;
            parent
        };
        let records = &mut self.levels[depth].records;
        // Header counts describe the ARPA before OOV filtering, so they are an
        // upper bound. Reserve once per large order instead of copying on growth.
        if records.is_empty() {
            if ng.counts[depth] > i32::MAX as usize {
                return Err(invalid("n-gram count exceeds Kaldi int32 range"));
            }
            records
                .try_reserve_exact(ng.counts[depth])
                .map_err(invalid)?;
        }
        records.push(Record {
            parent,
            word,
            logprob: ng.logprob,
            backoff: ng.backoff,
        });
        Ok(())
    }

    fn read(input: impl BufRead) -> PyResult<Self> {
        let mut builder = Self::default();
        let counts = read_ngrams(
            input,
            |token| {
                let word = token
                    .parse::<i32>()
                    .ok()
                    .filter(|v| *v > 0)
                    .ok_or_else(|| invalid(format!("invalid numeric word ID: {token}")))?;
                Ok(Some(word as u32))
            },
            |ng| builder.push(ng),
        )?;
        if builder.levels.is_empty() {
            return Err(invalid("empty integer ARPA"));
        }
        builder.seal(counts.len())?;
        Ok(builder)
    }

    // Parent-first lexical order guarantees that each child pointer is a
    // positive offset. Leaves get their log-probability packed into that slot.
    fn visit_states(
        &self,
        depth: usize,
        range: Range<usize>,
        visit: &mut impl FnMut(usize, usize, Range<usize>) -> PyResult<()>,
    ) -> PyResult<()> {
        let level = &self.levels[depth];
        for i in range {
            let children = level.children(i);
            if depth == 0 || !children.is_empty() || level.records[i].backoff != 0.0 {
                visit(depth, i, children.clone())?;
                if depth + 2 < self.levels.len() {
                    self.visit_states(depth + 1, children, visit)?;
                }
            }
        }
        Ok(())
    }

    fn write(&self, out: &mut impl Write, bos: i32, eos: i32, unk: i32) -> PyResult<()> {
        let unigrams = &self.levels[0].records;
        let num_words = unigrams
            .last()
            .and_then(|r| i32::try_from(u64::from(r.word) + 1).ok())
            .ok_or_else(|| invalid("missing or out-of-range unigram ID"))?;
        let n = self.levels.len();
        let mut offsets: Vec<Vec<i64>> = self
            .levels
            .iter()
            .take((n - 1).max(1))
            .map(|level| vec![0; level.records.len()])
            .collect();
        let mut size: i64 = 0;
        self.visit_states(0, 0..unigrams.len(), &mut |depth, i, children| {
            offsets[depth][i] = size;
            size += 3 + 2 * children.len() as i64;
            Ok(())
        })?;
        out.write_all(b"\0B<ConstArpaLm> <LmInfo> ")?;
        for v in [bos, eos, unk, n as i32] {
            tagged_i32(out, v)?;
        }
        out.write_all(b"</LmInfo> <LmStates> \x08")?;
        out.write_all(&size.to_le_bytes())?;
        let mut overflow = Vec::new();
        self.visit_states(0, 0..unigrams.len(), &mut |depth, i, children| {
            let r = &self.levels[depth].records[i];
            out.write_all(&r.logprob.to_le_bytes())?;
            out.write_all(&r.backoff.to_le_bytes())?;
            out.write_all(&(children.len() as i32).to_le_bytes())?;
            for child in children {
                let c = &self.levels[depth + 1].records[child];
                let child_addr = offsets.get(depth + 1).map_or(0, |next| next[child]);
                let info = if child_addr == 0 {
                    (c.logprob.to_bits() & !1) as i32
                } else {
                    let distance = child_addr - offsets[depth][i];
                    if distance <= i64::from(i32::MAX / 2) {
                        2 * distance as i32 + 1
                    } else {
                        let index = i32::try_from(overflow.len()).map_err(invalid)?;
                        overflow.push(child_addr + 1);
                        -index
                            .checked_mul(2)
                            .and_then(|v| v.checked_add(1))
                            .ok_or_else(|| invalid("overflow directory too large"))?
                    }
                };
                out.write_all(&c.word.to_le_bytes())?;
                out.write_all(&info.to_le_bytes())?;
            }
            Ok(())
        })?;
        out.write_all(b"</LmStates> <LmUnigram> ")?;
        tagged_i32(out, num_words)?;
        let mut unigrams = unigrams.iter().enumerate().peekable();
        for id in 0..num_words as u32 {
            let address = if let Some((i, _)) = unigrams.next_if(|(_, r)| r.word == id) {
                offsets[0][i] + 1
            } else {
                0
            };
            out.write_all(&address.to_le_bytes())?;
        }
        out.write_all(b"</LmUnigram> <LmOverflow> ")?;
        tagged_i32(out, i32::try_from(overflow.len()).map_err(invalid)?)?;
        for address in overflow {
            out.write_all(&address.to_le_bytes())?;
        }
        out.write_all(b"</LmOverflow> </ConstArpaLm> ")?;
        out.flush()?;
        Ok(())
    }
}

fn tagged_i32(out: &mut impl Write, v: i32) -> io::Result<()> {
    out.write_all(&[4])?;
    out.write_all(&v.to_le_bytes())
}

#[pyfunction]
fn arpa_to_const(
    py: Python<'_>,
    source: &str,
    destination: &str,
    bos: i32,
    eos: i32,
    unk: i32,
) -> PyResult<()> {
    py.detach(|| {
        if bos <= 0 || eos <= 0 || bos == eos {
            return Err(invalid("expected distinct positive BOS and EOS IDs"));
        }
        let model = read_input(source, |reader| Builder::read(reader))?;
        if destination == "-" {
            return model.write(&mut BufWriter::new(io::stdout().lock()), bos, eos, unk);
        }
        let path = Path::new(destination);
        let directory = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut temporary = tempfile::NamedTempFile::new_in(directory)?;
        model.write(
            &mut BufWriter::with_capacity(256 * 1024, temporary.as_file_mut()),
            bos,
            eos,
            unk,
        )?;
        temporary.persist(path).map_err(|e| e.error)?;
        Ok(())
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(arpa_to_const, module)?)
}
