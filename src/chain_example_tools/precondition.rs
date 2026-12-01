//! Apply a component-free nnet3 input descriptor to the frames supervised by
//! one chain example, then accumulate class-conditioned LDA moments.
use super::{
    codec::{Example, Index},
    unpack_record,
};
use crate::feature_archive::codec::{self, Matrix};
use crate::gmm::BinaryModel;
use crate::lattice::KaldiLattice;
use crate::lda_training::LdaStats;
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use rustfst::prelude::*;
use std::collections::HashMap;

struct Term {
    name: String,
    time: i32,
    fixed: bool,
}
struct InputProjection {
    dims: HashMap<String, usize>,
    terms: Vec<Term>,
}

impl InputProjection {
    fn parse(data: &[u8]) -> PyResult<Self> {
        let binary = data.starts_with(b"\0B");
        let body = data
            .strip_prefix(b"\0B")
            .unwrap_or(data)
            .strip_prefix(b"<Nnet3>")
            .ok_or_else(|| invalid("expected Kaldi Nnet3 raw network"))?;
        let end = body
            .windows(15)
            .position(|w| w == b"<NumComponents>")
            .ok_or_else(|| invalid("missing nnet3 component count"))?;
        let config = std::str::from_utf8(&body[..end]).map_err(invalid)?;
        let mut remainder = BinaryModel(&body[end..]);
        if binary {
            remainder.expect(b"<NumComponents> ")?;
            if remainder.size()? != 0 {
                return Err(invalid(
                    "chain LDA expects a component-free input projection network",
                ));
            }
            remainder.expect(b"</Nnet3> ")?;
        } else if std::str::from_utf8(remainder.0)
            .map_err(invalid)?
            .split_whitespace()
            .collect::<Vec<_>>()
            != ["<NumComponents>", "0", "</Nnet3>"]
        {
            return Err(invalid(
                "chain LDA expects a component-free input projection network",
            ));
        }
        let mut dims = HashMap::new();
        let mut descriptor = None;
        for line in config.trim().lines() {
            let line = line.trim();
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.first() == Some(&"input-node") {
                let n = fields
                    .iter()
                    .find_map(|f| f.strip_prefix("name="))
                    .ok_or_else(|| invalid("missing input name"))?;
                let d = fields
                    .iter()
                    .find_map(|f| f.strip_prefix("dim="))
                    .ok_or_else(|| invalid("missing input dimension"))?
                    .parse()
                    .map_err(invalid)?;
                if d == 0 || dims.insert(n.to_string(), d).is_some() {
                    return Err(invalid("invalid input name or dimension"));
                }
            } else if let Some(s) = line.strip_prefix("output-node name=output input=") {
                descriptor = Some(
                    s.split(" objective=")
                        .next()
                        .unwrap()
                        .replace(char::is_whitespace, ""),
                );
            } else {
                return Err(invalid(
                    "unsupported node in chain LDA initialization network",
                ));
            }
        }
        let desc = descriptor.ok_or_else(|| invalid("missing chain LDA output descriptor"))?;
        let mut terms = Vec::new();
        parse_terms(&desc, &mut terms)?;
        if terms.is_empty() || terms.iter().any(|t| !dims.contains_key(&t.name)) {
            return Err(invalid("unknown input in chain LDA descriptor"));
        }
        Ok(Self { dims, terms })
    }

    fn apply(&self, eg: &Example, output: &[Index]) -> PyResult<Matrix> {
        let mut inputs = HashMap::new();
        for io in &eg.inputs {
            let mat = codec::decode(&io.matrix).map_err(invalid)?;
            let by_index: HashMap<_, _> = io
                .indexes
                .iter()
                .enumerate()
                .map(|(r, idx)| ((idx.n, idx.t, idx.x), r))
                .collect();
            if self.dims.get(&io.name) != Some(&mat.cols) || by_index.len() != mat.rows {
                return Err(invalid(
                    "mismatched chain LDA input name, indexes or dimension",
                ));
            }
            inputs.insert(io.name.as_str(), (mat, by_index));
        }
        let cols = self.terms.iter().map(|t| self.dims[&t.name]).sum::<usize>();
        let mut data = Vec::new();
        for idx in output {
            for term in &self.terms {
                let (matrix, rows) = inputs
                    .get(term.name.as_str())
                    .ok_or_else(|| invalid(format!("missing input {}", term.name)))?;
                let t = if term.fixed {
                    term.time
                } else {
                    idx.t
                        .checked_add(term.time)
                        .ok_or_else(|| invalid("descriptor index overflow"))?
                };
                let row = rows
                    .get(&(idx.n, t, idx.x))
                    .ok_or_else(|| invalid(format!("missing {} input at frame {t}", term.name)))?;
                data.extend(
                    matrix.data[row * matrix.cols..(row + 1) * matrix.cols]
                        .iter()
                        .map(|v| f64::from(*v as f32)),
                );
            }
        }
        Ok(Matrix {
            rows: output.len(),
            cols,
            data,
        })
    }
}

fn parse_terms(desc: &str, out: &mut Vec<Term>) -> PyResult<()> {
    if let Some(list) = desc
        .strip_prefix("Append(")
        .and_then(|s| s.strip_suffix(')'))
    {
        let mut depth = 0usize;
        let mut start = 0;
        for (i, byte) in list.bytes().enumerate() {
            match byte {
                b'(' => depth += 1,
                b')' => {
                    depth = depth
                        .checked_sub(1)
                        .ok_or_else(|| invalid("invalid descriptor parentheses"))?
                }
                b',' if depth == 0 => {
                    parse_terms(&list[start..i], out)?;
                    start = i + 1;
                }
                _ => (),
            }
        }
        if depth != 0 {
            return Err(invalid("invalid descriptor parentheses"));
        }
        parse_terms(&list[start..], out)?;
    } else {
        let (name, time, fixed) = if let Some(f) = desc
            .strip_prefix("Offset(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let (name, time) = f
                .split_once(',')
                .ok_or_else(|| invalid("invalid Offset descriptor"))?;
            (name, time.parse().map_err(invalid)?, false)
        } else if let Some(f) = desc
            .strip_prefix("ReplaceIndex(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let (name, time) = f
                .split_once(",t,")
                .ok_or_else(|| invalid("expected a time ReplaceIndex descriptor"))?;
            (name, time.parse().map_err(invalid)?, true)
        } else {
            (desc, 0, false)
        };
        out.push(Term {
            name: name.to_owned(),
            time,
            fixed,
        });
    }
    Ok(())
}

#[pyfunction]
pub(super) fn _chain_acc_lda(
    rows: &Bound<'_, PyAny>,
    raw_nnet: &[u8],
    prune: f32,
) -> PyResult<(LdaStats, usize)> {
    let projection = InputProjection::parse(raw_nnet)?;
    let mut stats = LdaStats::new(None, prune)?;
    let mut count = 0;
    for item in rows.try_iter()? {
        let (_key, eg) = unpack_record(&item?)?;
        if eg.outputs.len() != 1 || eg.outputs[0].sequences != 1 || eg.outputs[0].name != "output" {
            return Err(invalid(
                "expected one unmerged supervision named output for LDA",
            ));
        }
        let sup = &eg.outputs[0];
        let features = projection.apply(&eg, &sup.indexes)?;
        let graph = sup.fst.unpack(sup.pdfs)?;
        let mut states = Vec::new();
        for s in graph.states_iter() {
            let final_weight = graph
                .final_weight(s)
                .map_err(invalid)?
                .map(|f| (*f.value(), 0., vec![]));
            let arcs = graph
                .get_trs(s)
                .map_err(invalid)?
                .trs()
                .iter()
                .map(|a| {
                    let labels = if a.ilabel == 0 {
                        vec![]
                    } else {
                        vec![a.ilabel]
                    };
                    (
                        a.nextstate as usize,
                        a.olabel,
                        *a.weight.value(),
                        0.,
                        labels,
                    )
                })
                .collect();
            states.push((final_weight, arcs));
        }
        let lat = KaldiLattice {
            states,
            start: graph.start().unwrap() as usize,
            compact: false,
        };
        stats.accumulate_pdf_rows(sup.pdfs, &features, lat.posteriors(1., 1.)?)?;
        count += 1;
    }
    Ok((stats, count))
}
