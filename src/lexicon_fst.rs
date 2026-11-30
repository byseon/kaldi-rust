//! Static pronunciation lexicons with context-independent or word-dependent
//! optional silence, as used by the two language preparations in Mini LibriSpeech.
use crate::arpa::Symbols;
use crate::fst_tools::{fst_add_self_loops, fst_arc_sort, save_vector};
use crate::train_graph_model::invalid;
use pyo3::{prelude::*, types::PyBytes};
use rustfst::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

type Graph = VectorFst<TropicalWeight>;

fn label(table: &Symbols, name: &str) -> PyResult<u32> {
    table
        .ids
        .get(name)
        .copied()
        .ok_or_else(|| invalid(format!("unknown lexicon symbol {name:?}")))
}

fn positive(value: &str) -> PyResult<f64> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| {
            invalid(format!(
                "expected a positive finite probability or correction: {value}"
            ))
        })
}

fn silence_costs(p: f64) -> PyResult<(f64, f64)> {
    if p > 0. && p < 1. {
        Ok((-(1. - p).ln(), -p.ln()))
    } else {
        Err(invalid(
            "silence probability must be strictly between zero and one",
        ))
    }
}

fn arc(g: &mut Graph, src: u32, dest: u32, phone: u32, word: u32, cost: f64) -> PyResult<()> {
    g.add_tr(src, Tr::new(phone, word, cost as f32, dest))
        .map_err(invalid)
}

fn sentence_probs(path: &Path) -> PyResult<(f64, f64, f64)> {
    let mut values = HashMap::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        let fields: Vec<_> = line.split_ascii_whitespace().collect();
        if fields.len() != 2
            || values
                .insert(fields[0].to_owned(), positive(fields[1])?)
                .is_some()
        {
            return Err(invalid("invalid or duplicate entry in silprob.txt"));
        }
    }
    let get = |k: &str| {
        values
            .get(k)
            .copied()
            .ok_or_else(|| invalid(format!("missing {k} in silprob.txt")))
    };
    get("overall")?;
    Ok((get("<s>")?, -get("</s>_n")?.ln(), -get("</s>_s")?.ln()))
}

fn simple_pron(
    g: &mut Graph,
    loop_state: u32,
    phones: &[u32],
    word: u32,
    pron_cost: f64,
    silence: Option<(f64, f64)>,
) -> PyResult<()> {
    let mut state = loop_state;
    let mut word = word;
    let mut cost = pron_cost;
    for &phone in &phones[..phones.len() - 1] {
        let next = g.add_state();
        arc(g, state, next, phone, word, cost)?;
        state = next;
        word = 0;
        cost = 0.;
    }
    let last = phones[phones.len() - 1];
    if let Some((skip, take)) = silence {
        arc(g, state, loop_state, last, word, skip + cost)?;
        arc(g, state, 2, last, word, take + cost)
    } else {
        arc(g, state, loop_state, last, word, cost)
    }
}

struct WordSilence {
    phone: u32,
    disambig: u32,
}

impl WordSilence {
    fn pronunciation(
        &self,
        g: &mut Graph,
        phones: &[u32],
        word: u32,
        pron_cost: f64,
        fields: &[&str],
    ) -> PyResult<()> {
        let (skip, take) = silence_costs(positive(fields[2])?)?;
        let mut state = g.add_state();
        arc(
            g,
            1,
            state,
            phones[0],
            word,
            pron_cost - positive(fields[4])?.ln(),
        )?;
        arc(
            g,
            2,
            state,
            phones[0],
            word,
            pron_cost - positive(fields[3])?.ln(),
        )?;
        for &phone in &phones[1..] {
            let next = g.add_state();
            arc(g, state, next, phone, 0, 0.)?;
            state = next;
        }
        arc(g, state, 1, self.disambig, 0, skip)?;
        arc(g, state, 2, self.phone, 0, take)
    }
}

/// Compile a prepared UTF-8 lexiconp file into an output-sorted static L FST.
/// Supply silprob.txt for the word-dependent lexiconp_silprob format. Optional
/// (phone, word) disambiguation pairs add the self-loops used in L_disambig.
#[pyfunction(signature=(lexicon, phones, words, *, silence_phone=None, silence_probability=0.0,
                        silence_disambiguation=None, silence_probabilities=None, disambiguation_pairs=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_lexicon_fst<'py>(
    py: Python<'py>,
    lexicon: PathBuf,
    phones: PathBuf,
    words: PathBuf,
    silence_phone: Option<&str>,
    silence_probability: f64,
    silence_disambiguation: Option<&str>,
    silence_probabilities: Option<PathBuf>,
    disambiguation_pairs: Option<Vec<(i32, i32)>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let data = py.detach(|| {
        let phone_table = Symbols::load(&phones)?;
        let word_table = Symbols::load(&words)?;
        if label(&phone_table, "<eps>")? != 0 || label(&word_table, "<eps>")? != 0 {
            return Err(invalid(
                "expected epsilon at index zero in both symbol tables",
            ));
        }
        let ending = silence_probabilities
            .as_deref()
            .map(sentence_probs)
            .transpose()?;
        let p = ending.map_or(silence_probability, |(initial, _, _)| initial);
        let costs = if p == 0. && ending.is_none() {
            None
        } else {
            Some(silence_costs(p)?)
        };
        let mut g = Graph::new();
        g.add_state();
        g.set_start(0).map_err(invalid)?;
        let mut word_silence = None;
        let loop_state = if let Some((skip, take)) = costs {
            let silence = label(
                &phone_table,
                silence_phone.ok_or_else(|| invalid("missing silence_phone"))?,
            )?;
            let disambig = silence_disambiguation
                .map(|name| label(&phone_table, name))
                .transpose()?;
            g.add_states(2);
            if let Some((_, non_sil_end, sil_end)) = ending {
                let disambig = disambig.unwrap_or(0);
                arc(&mut g, 0, 1, disambig, 0, skip)?;
                arc(&mut g, 0, 2, silence, 0, take)?;
                g.set_final(1, non_sil_end as f32).map_err(invalid)?;
                g.set_final(2, sil_end as f32).map_err(invalid)?;
                word_silence = Some(WordSilence {
                    phone: silence,
                    disambig,
                });
            } else {
                arc(&mut g, 0, 1, 0, 0, skip)?;
                arc(&mut g, 0, 2, 0, 0, take)?;
                if let Some(symbol) = disambig {
                    let state = g.add_state();
                    arc(&mut g, 2, state, silence, 0, 0.)?;
                    arc(&mut g, state, 1, symbol, 0, 0.)?;
                } else {
                    arc(&mut g, 2, 1, silence, 0, 0.)?;
                }
            }
            1
        } else {
            0
        };
        if word_silence.is_none() {
            g.set_final(loop_state, 0.).map_err(invalid)?;
        }
        let prefix = if word_silence.is_some() { 5 } else { 2 };
        let mut lines = 0;
        for line in BufReader::new(File::open(lexicon)?).lines() {
            let line = line?;
            lines += 1;
            let fields: Vec<_> = line.split_ascii_whitespace().collect();
            if fields.len() < prefix || fields[0] == "<eps>" {
                return Err(invalid(format!("invalid lexicon entry at line {lines}")));
            }
            let word = label(&word_table, fields[0])?;
            let cost = -positive(fields[1])?.ln();
            let mut pron = fields[prefix..]
                .iter()
                .map(|s| label(&phone_table, s))
                .collect::<PyResult<Vec<_>>>()?;
            if pron.is_empty() {
                pron.push(0);
            }
            if let Some(silence) = &word_silence {
                silence.pronunciation(&mut g, &pron, word, cost, &fields)?;
            } else {
                simple_pron(&mut g, loop_state, &pron, word, cost, costs)?;
            }
        }
        if lines == 0 {
            return Err(invalid("empty pronunciation lexicon"));
        }
        save_vector(&g, Default::default())
    })?;
    if let Some(pairs) = disambiguation_pairs {
        let (inputs, outputs) = pairs.into_iter().unzip();
        let looped = fst_add_self_loops(py, &data, inputs, outputs)?;
        drop(data);
        fst_arc_sort(py, looped.bind(py).as_bytes(), false)
    } else {
        fst_arc_sort(py, &data, false)
    }
}
