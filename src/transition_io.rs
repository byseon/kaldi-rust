//! Copy the TransitionModel prefix of a standalone or combined Kaldi acoustic model.
use crate::gmm::BinaryModel;
use crate::mono::{Output, Topology as TextTopology};
use crate::train_graph_model::{invalid, Topology};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::fmt::Write;

fn text_to_binary(input: &[u8]) -> PyResult<Vec<u8>> {
    let end = b"</TransitionModel>";
    let len = input
        .windows(end.len())
        .position(|w| w == end)
        .ok_or_else(|| invalid("missing </TransitionModel>"))?
        + end.len();
    let text = std::str::from_utf8(&input[..len])
        .map_err(invalid)?
        .trim_start()
        .strip_prefix("<TransitionModel>")
        .ok_or_else(|| invalid("expected <TransitionModel>"))?;
    let (topo, fields) = text
        .split_once("</Topology>")
        .ok_or_else(|| invalid("missing </Topology>"))?;
    let topo = format!("{}</Topology>", topo.trim_start());
    let mut out = Output::new(true);
    out.token("<TransitionModel>");
    TextTopology::read(&topo)?.write(&mut out, &topo)?;
    let mut tokens = fields.split_whitespace();
    let tag = tokens
        .next()
        .ok_or_else(|| invalid("expected transition tuples"))?;
    let (width, close) = match tag {
        "<Triples>" => (3, "</Triples>"),
        "<Tuples>" => (4, "</Tuples>"),
        _ => return Err(invalid("expected <Triples> or <Tuples>")),
    };
    out.token(tag);
    let mut integer = || -> PyResult<i32> {
        tokens
            .next()
            .ok_or_else(|| invalid("truncated transition tuples"))?
            .parse()
            .map_err(invalid)
    };
    let count = integer()?;
    if count <= 0 {
        return Err(invalid("expected nonempty transition tuples"));
    }
    out.int(count);
    for _ in 0..count {
        for _ in 0..width {
            out.int(integer()?);
        }
    }
    for expected in [close, "<LogProbs>", "["] {
        if tokens.next() != Some(expected) {
            return Err(invalid(format!("expected {expected}")));
        }
    }
    out.token(close);
    out.token("<LogProbs>");
    let mut probs = Vec::new();
    loop {
        match tokens.next() {
            Some("]") => break,
            Some(t) => probs.push(t.parse::<f32>().map_err(invalid)?),
            None => return Err(invalid("unterminated LogProbs vector")),
        }
    }
    if tokens.next() != Some("</LogProbs>") || tokens.next() != Some("</TransitionModel>") {
        return Err(invalid("invalid transition model ending"));
    }
    out.dense(&probs, false);
    out.token("</LogProbs>");
    out.token("</TransitionModel>");
    Ok(out.bytes)
}

fn text_model(topo: &Topology, probs: &[f64]) -> String {
    let hmm = topo
        .entries
        .iter()
        .flatten()
        .all(|s| s.forward == s.looping);
    let mut text = "<TransitionModel>\n<Topology>\n".to_owned();
    for (idx, entry) in topo.entries.iter().enumerate() {
        text.push_str("<TopologyEntry>\n<ForPhones>\n");
        for (phone, &i) in topo.phone_entry.iter().enumerate() {
            if i == idx as i32 {
                write!(text, "{phone} ").unwrap();
            }
        }
        text.push_str("\n</ForPhones>\n");
        for (i, s) in entry.iter().enumerate() {
            write!(text, "<State> {i} ").unwrap();
            if s.forward >= 0 {
                if hmm {
                    write!(text, "<PdfClass> {} ", s.forward).unwrap();
                } else {
                    write!(
                        text,
                        "<ForwardPdfClass> {} <SelfLoopPdfClass> {} ",
                        s.forward, s.looping
                    )
                    .unwrap();
                }
            }
            for (dest, p) in &s.arcs {
                write!(text, "<Transition> {dest} {p} ").unwrap();
            }
            text.push_str("</State>\n");
        }
        text.push_str("</TopologyEntry>\n");
    }
    let tag = if hmm { "Triples" } else { "Tuples" };
    writeln!(text, "</Topology>\n<{tag}> {}", topo.tuples.len()).unwrap();
    for &(phone, state, forward, looping) in &topo.tuples {
        write!(text, "{phone} {state} {forward}").unwrap();
        if !hmm {
            write!(text, " {looping}").unwrap();
        }
        text.push('\n');
    }
    write!(text, "</{tag}>\n<LogProbs>\n [ ").unwrap();
    for &p in probs {
        write!(text, "{} ", p as f32).unwrap();
    }
    text.push_str("]\n</LogProbs>\n</TransitionModel>\n");
    text
}

#[pyfunction]
pub(crate) fn copy_transition_model<'py>(
    py: Python<'py>,
    input: &[u8],
    binary: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let converted;
    let source = if input.starts_with(b"\0B") {
        input
    } else {
        converted = text_to_binary(input)?;
        &converted
    };
    let mut reader = BinaryModel(&source[2..]);
    let (topo, probs, _) = Topology::read(&mut reader)?;
    if binary {
        return Ok(PyBytes::new(py, &source[..source.len() - reader.0.len()]));
    }
    Ok(PyBytes::new(py, text_model(&topo, &probs).as_bytes()))
}

#[pyfunction]
pub(crate) fn copy_tree<'py>(
    py: Python<'py>,
    input: &[u8],
    binary: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let data =
        py.detach(|| crate::train_graph_model::Tree::read(input).map(|tree| tree.encode(binary)))?;
    Ok(PyBytes::new(py, &data))
}
