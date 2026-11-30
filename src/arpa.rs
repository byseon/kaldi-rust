//! Compile an ARPA backoff language model to a standard-arc OpenFst grammar.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Command, Stdio};

fn invalid(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

pub(crate) fn read_input<T>(
    source: &str,
    parse: impl FnOnce(&mut dyn BufRead) -> PyResult<T>,
) -> PyResult<T> {
    if source == "-" {
        return parse(&mut io::stdin().lock());
    }
    if let Some(pipe) = source.trim_end().strip_suffix('|') {
        // This is a user-supplied trusted Kaldi rxfilename, such as the
        // recipe's gunzip | map_arpa_lm.pl pipeline.
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(pipe)
            .stdout(Stdio::piped())
            .spawn()?;
        let model = parse(&mut BufReader::new(child.stdout.take().unwrap()));
        let status = child.wait()?;
        if !status.success() {
            return Err(invalid(format!("ARPA input pipeline exited with {status}")));
        }
        return model;
    }
    parse(&mut BufReader::new(File::open(source)?))
}

#[derive(Default)]
pub(crate) struct Symbols {
    pub(crate) ids: HashMap<String, Label>,
    next: Label,
}

impl Symbols {
    pub(crate) fn load(path: impl AsRef<Path>) -> PyResult<Self> {
        let mut symbols = Self::default();
        let mut seen_ids = HashSet::new();
        let file = BufReader::new(File::open(path)?);
        for line in file.lines() {
            let line = line?;
            let mut fields = line.split_whitespace();
            let Some(word) = fields.next() else { continue };
            let id = fields
                .next()
                .and_then(|field| field.parse::<i32>().ok())
                .filter(|n| *n >= 0)
                .ok_or_else(|| invalid("invalid word ID in symbol table"))?
                as Label;
            if fields.next().is_some()
                || !seen_ids.insert(id)
                || symbols.ids.insert(word.to_owned(), id).is_some()
            {
                return Err(invalid(
                    "duplicate ID, duplicate word, or extra column in symbol table",
                ));
            }
            symbols.next = symbols.next.max(id + 1);
        }
        Ok(symbols)
    }

    fn add(&mut self, word: &str) -> PyResult<Label> {
        if let Some(&id) = self.ids.get(word) {
            return Ok(id);
        }
        if self.next > i32::MAX as Label {
            return Err(invalid("symbol table exceeds OpenFst label range"));
        }
        let id = self.next;
        self.next += 1;
        self.ids.insert(word.to_owned(), id);
        Ok(id)
    }

    fn ordered(&self) -> Vec<(&str, Label)> {
        let mut pairs: Vec<_> = self
            .ids
            .iter()
            .map(|(word, &id)| (word.as_str(), id))
            .collect();
        pairs.sort_unstable_by_key(|&(_, id)| id);
        pairs
    }

    pub(crate) fn binary(&self, name: &str) -> PyResult<Vec<u8>> {
        let mut bytes = 2_125_658_996i32.to_le_bytes().to_vec();
        fn string(bytes: &mut Vec<u8>, text: &str) -> PyResult<()> {
            let len = i32::try_from(text.len()).map_err(invalid)?;
            bytes.extend(len.to_le_bytes());
            bytes.extend(text.as_bytes());
            Ok(())
        }
        string(&mut bytes, name)?;
        bytes.extend(i64::from(self.next).to_le_bytes());
        bytes.extend((self.ids.len() as i64).to_le_bytes());
        for (word, id) in self.ordered() {
            string(&mut bytes, word)?;
            bytes.extend(i64::from(id).to_le_bytes());
        }
        Ok(bytes)
    }
}

#[derive(Default)]
struct HistoryState {
    backoff: Option<(usize, f32)>,
    final_cost: Option<f32>,
    words: Vec<(Label, usize, f32)>,
}

struct Grammar {
    states: Vec<HistoryState>,
    histories: HashMap<Box<[Label]>, usize>,
    bos: Label,
    eos: Label,
    backoff_label: Label,
    start: Option<usize>,
    explicit_end: Option<usize>,
}

impl Grammar {
    fn new(bos: Label, eos: Label, backoff_label: Label) -> Self {
        let mut states = vec![HistoryState::default()];
        let explicit_end = if backoff_label == 0 {
            states.push(HistoryState {
                final_cost: Some(0.0),
                ..HistoryState::default()
            });
            Some(1)
        } else {
            None
        };
        Self {
            states,
            histories: HashMap::from([(Box::<[Label]>::default(), 0)]),
            bos,
            eos,
            backoff_label,
            start: None,
            explicit_end,
        }
    }

    fn history_state(&mut self, key: &[Label], backoff: f32) -> usize {
        if let Some(&id) = self.histories.get(key) {
            return id;
        }
        // The empty history always exists. Pruned lower orders may be missing.
        let mut suffix = &key[1..];
        let dest = loop {
            if let Some(&id) = self.histories.get(suffix) {
                break id;
            }
            suffix = &suffix[1..];
        };
        let state = self.states.len();
        self.states.push(HistoryState {
            backoff: Some((dest, backoff)),
            ..HistoryState::default()
        });
        self.histories.insert(key.into(), state);
        state
    }

    fn add(
        &mut self,
        words: &[Label],
        mut cost: f32,
        backoff: f32,
        highest: bool,
    ) -> PyResult<Option<&'static str>> {
        let (&word, prefix) = words.split_last().unwrap(); // the parser requires order >= 1
        if words[1..].contains(&self.bos) || prefix.contains(&self.eos) {
            return Ok(Some("invalid sentence boundary placement"));
        }
        let Some(&prefix_state) = self.histories.get(prefix) else {
            return Ok(Some("absent lower-order history"));
        };
        let mut source = prefix_state;
        if word == 0 || word == self.backoff_label {
            return Err(invalid("epsilon or disambiguation symbol in an n-gram"));
        }
        let dest = if word == self.eos {
            if let Some(end) = self.explicit_end {
                end
            } else {
                self.states[source].final_cost = Some(cost);
                return Ok(None);
            }
        } else {
            self.history_state(if highest { &words[1..] } else { words }, backoff)
        };
        if word == self.bos {
            if self.backoff_label != 0 {
                self.start = Some(dest);
                return Ok(None);
            }
            source = self.states.len();
            self.states.push(HistoryState::default());
            self.start = Some(source);
            cost = 0.0;
        }
        self.states[source].words.push((word, dest, cost));
        Ok(None)
    }

    fn finish(self, sort: bool) -> PyResult<VectorFst<TropicalWeight>> {
        let start = self
            .start
            .ok_or_else(|| invalid("ARPA model lacks a beginning-of-sentence unigram"))?;
        drop(self.histories);
        // In disambiguated grammars, a nonfinal history having only a backoff arc
        // contributes its backoff cost but consumes no disambiguation label.
        // Backoffs always point to states created earlier, so resolve chains once.
        let mut fst = VectorFst::new();
        let mut targets: Vec<(StateId, f32)> = Vec::with_capacity(self.states.len());
        let mut source_ids = Vec::with_capacity(self.states.len());
        for (index, state) in self.states.iter().enumerate() {
            if self.backoff_label != 0
                && index != start
                && state.words.is_empty()
                && state.final_cost.is_none()
            {
                if let Some((parent, weight)) = state.backoff {
                    let (dest, suffix_cost) = targets[parent];
                    targets.push((dest, weight + suffix_cost));
                    source_ids.push(None);
                    continue;
                }
            }
            let id = fst.add_state();
            targets.push((id, 0.0));
            source_ids.push(Some(id));
        }
        fst.set_start(targets[start].0).map_err(invalid)?;
        for (state, source) in self.states.into_iter().zip(source_ids) {
            let Some(source) = source else {
                continue;
            };
            if let Some(weight) = state.final_cost {
                fst.set_final(source, weight).map_err(invalid)?;
            }
            if let Some((dest, cost)) = state.backoff {
                let label = if state.words.is_empty() && state.final_cost.is_none() {
                    0
                } else {
                    self.backoff_label
                };
                let (dest, suffix_cost) = targets[dest];
                fst.add_tr(source, Tr::new(label, 0, cost + suffix_cost, dest))
                    .map_err(invalid)?;
            }
            for (word, dest, cost) in state.words {
                let (dest, suffix_cost) = targets[dest];
                fst.add_tr(source, Tr::new(word, word, cost + suffix_cost, dest))
                    .map_err(invalid)?;
            }
        }
        if self.backoff_label != 0 {
            connect(&mut fst).map_err(invalid)?;
        }
        if sort {
            tr_sort(&mut fst, ILabelCompare {});
        }
        Ok(fst)
    }
}

pub(crate) struct NGram<'a> {
    pub words: &'a [Label],
    pub order: usize,
    pub counts: &'a [usize],
    pub line: usize,
    pub logprob: f32,
    pub backoff: f32,
}

/// Parse both symbol ARPAs and the integer-mapped ARPAs used for const LMs.
/// A vocabulary lookup returning None marks an OOV: the word slice then stops
/// at that position but the remaining columns are still syntax-checked.
pub(crate) fn read_ngrams(
    input: impl BufRead,
    mut lookup: impl FnMut(&str) -> PyResult<Option<Label>>,
    mut visit: impl FnMut(NGram<'_>) -> PyResult<()>,
) -> PyResult<Vec<usize>> {
    let mut header = false;
    let mut counts: Vec<usize> = Vec::new();
    let mut order = 0;
    let mut observed = 0;
    let mut words = Vec::new();
    let mut lines = input;
    let mut line = String::new();
    let mut line_number = 0;
    loop {
        line.clear();
        if lines.read_line(&mut line)? == 0 {
            break;
        }
        line_number += 1;
        let record = line.trim();
        if record.is_empty() {
            continue;
        }
        if !header {
            header = record == "\\data\\";
            continue;
        }
        if record == "\\end\\" && order == counts.len() && order > 0 {
            return Ok(counts);
        }
        if record.starts_with('\\') {
            let section = record
                .strip_prefix('\\')
                .and_then(|s| s.strip_suffix("-grams:"))
                .and_then(|s| s.parse::<usize>().ok());
            if section != Some(order + 1) || order >= counts.len() {
                return Err(invalid(format!(
                    "unexpected ARPA directive at line {line_number}"
                )));
            }
            order += 1;
            observed = 0;
            continue;
        }
        if order == 0 {
            let Some((left, right)) = record.split_once('=') else {
                continue;
            };
            let Some(n) = left
                .strip_prefix("ngram")
                .and_then(|w| w.trim().parse::<usize>().ok())
            else {
                continue;
            };
            if n != counts.len() + 1 {
                return Err(invalid("expected consecutive ARPA n-gram counts"));
            }
            counts.push(
                right
                    .trim()
                    .parse()
                    .map_err(|_| invalid("invalid ARPA n-gram count"))?,
            );
            continue;
        }
        observed += 1;
        if observed > counts[order - 1] {
            return Err(invalid(format!(
                "too many {order}-grams at line {line_number}"
            )));
        }
        let mut fields = record.split_ascii_whitespace();
        let high = order == counts.len();
        let logprob = |token: &str| -> PyResult<f32> {
            let value = token
                .parse::<f32>()
                .map_err(|_| invalid(format!("bad ARPA weight at line {line_number}")))?;
            if value.is_nan() {
                return Err(invalid(format!("NaN weight at line {line_number}")));
            }
            Ok((f64::from(value) * std::f64::consts::LN_10) as f32)
        };
        let weight = logprob(fields.next().unwrap())?;
        words.clear();
        let mut oov = false;
        for _ in 0..order {
            let token = fields
                .next()
                .ok_or_else(|| invalid(format!("short n-gram at line {line_number}")))?;
            if oov {
                continue;
            }
            let Some(id) = lookup(token)? else {
                oov = true;
                continue;
            };
            if id == 0 {
                return Err(invalid(format!(
                    "epsilon in ARPA model at line {line_number}"
                )));
            }
            words.push(id);
        }
        let backoff = match fields.next() {
            Some(token) if !high && fields.next().is_none() => logprob(token)?,
            Some(_) => {
                return Err(invalid(format!(
                    "unexpected column in n-gram at line {line_number}"
                )))
            }
            None => 0.0,
        };
        visit(NGram {
            words: &words,
            order,
            counts: &counts,
            line: line_number,
            logprob: weight,
            backoff,
        })?;
    }
    Err(invalid("missing or premature end of ARPA file"))
}

fn read_arpa(
    input: impl BufRead,
    grammar: &mut Grammar,
    symbols: &mut Symbols,
    add_words: bool,
    max_warnings: i32,
) -> PyResult<()> {
    let mut warnings = 0;
    read_ngrams(
        input,
        |word| {
            if add_words {
                Ok(Some(symbols.add(word)?))
            } else {
                Ok(symbols.ids.get(word).copied())
            }
        },
        |ng| {
            let warning = if ng.words.len() != ng.order {
                Some("word absent from symbol table")
            } else {
                grammar.add(
                    ng.words,
                    -ng.logprob,
                    -ng.backoff,
                    ng.order == ng.counts.len(),
                )?
            };
            if let Some(reason) = warning {
                if max_warnings < 0 || warnings < max_warnings {
                    eprintln!("arpa2fst: skipping line {}: {reason}", ng.line);
                }
                warnings += 1;
            }
            Ok(())
        },
    )?;
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn arpa_to_fst(
    py: Python<'_>,
    input: &str,
    output: &str,
    read_symbols: &str,
    write_symbols: &str,
    bos: &str,
    eos: &str,
    disambig: &str,
    sort: bool,
    keep_symbols: bool,
    max_warnings: i32,
) -> PyResult<()> {
    py.detach(|| {
        let generate = read_symbols.is_empty();
        let mut symbols = if generate {
            Symbols::default()
        } else {
            Symbols::load(read_symbols)?
        };
        if generate {
            symbols.add("<eps>")?;
        }
        let disambig = if disambig.is_empty() {
            0
        } else if generate {
            symbols.add(disambig)?
        } else {
            *symbols
                .ids
                .get(disambig)
                .ok_or_else(|| invalid("missing disambiguation symbol in word table"))?
        };
        let (bos, eos) = (symbols.add(bos)?, symbols.add(eos)?);
        if bos == 0 || eos == 0 || bos == eos {
            return Err(invalid("BOS and EOS must be distinct and non-epsilon"));
        }
        let mut grammar = Grammar::new(bos, eos, disambig);
        read_input(input, |reader| {
            read_arpa(reader, &mut grammar, &mut symbols, generate, max_warnings)
        })?;
        let fst = grammar.finish(sort)?;
        if !write_symbols.is_empty() {
            let mut writer = BufWriter::new(File::create(write_symbols)?);
            for (word, id) in symbols.ordered() {
                writeln!(writer, "{word}\t{id}")?;
            }
            writer.flush()?;
        }
        let mut writer: Box<dyn Write> = if output == "-" {
            Box::new(io::stdout().lock())
        } else {
            Box::new(BufWriter::new(File::create(Path::new(output))?))
        };
        if keep_symbols || (generate && write_symbols.is_empty()) {
            // rustfst's SymbolTable requires contiguous keys. OpenFst permits
            // sparse IDs, so attach the two original symbol mappings verbatim.
            let mut bytes = Vec::new();
            fst.store(&mut bytes).map_err(invalid)?;
            let table = symbols.binary(if generate { output } else { read_symbols })?;
            // Standard vector FST v2 header: symbol bits at byte 30, body at byte 66.
            bytes[30] |= 3;
            writer.write_all(&bytes[..66])?;
            writer.write_all(&table)?;
            writer.write_all(&table)?;
            writer.write_all(&bytes[66..])?;
        } else {
            fst.store(&mut writer).map_err(invalid)?;
        }
        writer.flush()?;
        Ok(())
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(arpa_to_fst, module)?)
}
