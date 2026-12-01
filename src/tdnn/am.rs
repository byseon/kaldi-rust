//! AmNnetSimple consists of the raw network, its two contexts, and the pdf priors.
//! The joint pdf enumeration follows Kaldi tree/context-dep.cc.
//! See licenses/Kaldi-port-notices.txt for the upstream attributions.
use super::{raw::binary_vector, ChainTdnn};
use crate::gmm::BinaryModel;
use crate::mono::{Output, Topology};
use crate::train_graph_model::{invalid, Tree};
use pyo3::{prelude::*, types::PyBytes};
use std::collections::BTreeSet;

fn text_vector(text: &str, dim: usize) -> PyResult<Vec<f32>> {
    let values = text
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.trim_end().strip_suffix(']'))
        .ok_or_else(|| invalid("expected a bracketed Kaldi vector"))?
        .split_whitespace()
        .map(|s| s.parse::<f32>().map_err(invalid))
        .collect::<PyResult<Vec<_>>>()?;
    if (!values.is_empty() && values.len() != dim) || values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("invalid acoustic prior vector"));
    }
    Ok(values)
}

fn vector(input: &mut BinaryModel, tag: &[u8], dim: usize) -> PyResult<Vec<f32>> {
    let values = binary_vector(input, tag, dim)?
        .into_iter()
        .map(|x| x as f32)
        .collect();
    if !input.0.iter().all(u8::is_ascii_whitespace) {
        return Err(invalid("trailing data after acoustic prior vector"));
    }
    Ok(values)
}

#[pyfunction]
pub(super) fn _tdnn_read_am(bytes: &[u8]) -> PyResult<(ChainTdnn, Vec<f32>)> {
    let (net, priors) = if bytes.starts_with(b"\0B") {
        let (net, rest) = ChainTdnn::parse_binary_prefix(bytes)?;
        let mut input = BinaryModel(rest);
        for tag in [b"<LeftContext> " as &[u8], b"<RightContext> "] {
            input.expect(tag)?;
            input.integer()?;
        }
        let priors = vector(&mut input, b"<Priors> ", net.num_pdfs())?;
        (net, priors)
    } else {
        let text = std::str::from_utf8(bytes).map_err(invalid)?;
        let (raw, rest) = text
            .split_once("<LeftContext>")
            .ok_or_else(|| invalid("missing <LeftContext>"))?;
        let net = ChainTdnn::parse(raw).map_err(invalid)?;
        let (left, rest) = rest
            .split_once("<RightContext>")
            .ok_or_else(|| invalid("missing <RightContext>"))?;
        let (right, rest) = rest
            .split_once("<Priors>")
            .ok_or_else(|| invalid("missing <Priors>"))?;
        left.trim().parse::<i32>().map_err(invalid)?;
        right.trim().parse::<i32>().map_err(invalid)?;
        let priors = text_vector(rest, net.num_pdfs())?;
        (net, priors)
    };
    if net.output_name != "output" {
        return Err(invalid("an acoustic model requires a node named output"));
    }
    Ok((net, priors))
}

#[pyfunction]
pub(super) fn _tdnn_write_am<'py>(
    py: Python<'py>,
    net: &ChainTdnn,
    priors: Vec<f32>,
    binary: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    if net.output_name != "output" || (!priors.is_empty() && priors.len() != net.num_pdfs()) {
        return Err(invalid(
            "expected an output node and matching acoustic priors",
        ));
    }
    let left = net
        .offsets
        .iter()
        .copied()
        .min()
        .unwrap()
        .min(0)
        .checked_neg()
        .ok_or_else(|| invalid("left context exceeds int32 range"))?;
    let right = net.offsets.iter().copied().max().unwrap().max(0);
    let mut trailer = Output::new(binary);
    trailer.token("<LeftContext>");
    trailer.int(left);
    trailer.token("<RightContext>");
    trailer.int(right);
    trailer.token("<Priors>");
    trailer.dense(&priors, false);
    let mut data = Vec::new();
    net.write_raw(&mut data, binary)
        .map_err(crate::python_error)?;
    let header = if binary { 2 } else { 0 };
    data.extend_from_slice(&trailer.bytes[header..]);
    Ok(PyBytes::new(py, &data[header..]))
}

#[pyfunction]
pub(super) fn _tdnn_adjust_priors(data: &[u8], dim: usize) -> PyResult<Vec<f32>> {
    let mut priors = if let Some(raw) = data.strip_prefix(b"\0B") {
        vector(&mut BinaryModel(raw), b"", dim)?
    } else {
        text_vector(std::str::from_utf8(data).map_err(invalid)?, dim)?
    };
    let total: f32 = priors.iter().sum();
    if !total.is_finite() || total <= 0. || priors.iter().any(|p| *p < 0.) {
        return Err(invalid(
            "expected nonnegative posterior counts with positive finite sum",
        ));
    }
    let inv = total.recip();
    for p in &mut priors {
        *p *= inv;
    }
    Ok(priors)
}

// A self-loop and a forward pdf are evaluated on the same phone context.
// Recurse only where both leaves are still ambiguous, including the boundary phone.
fn pdf_pairs(
    tree: &Tree,
    phones: &[i32],
    classes: (i32, i32),
    event: &mut Vec<(i32, i32)>,
    pairs: &mut BTreeSet<(i32, i32)>,
) -> PyResult<()> {
    event[0].1 = classes.0;
    let forward = tree.possible_pdfs(event);
    if classes.0 == classes.1 {
        pairs.extend(forward.into_iter().map(|p| (p as i32, p as i32)));
        return Ok(());
    }
    event[0].1 = classes.1;
    let looping = tree.possible_pdfs(event);
    if forward.len() <= 1 || looping.len() <= 1 {
        for f in forward {
            pairs.extend(looping.iter().map(|l| (f as i32, *l as i32)));
        }
    } else {
        let position = (1..tree.width)
            .flat_map(|distance| {
                [
                    tree.central.checked_sub(distance),
                    Some(tree.central + distance),
                ]
            })
            .flatten()
            .find(|&p| p < tree.width && !event.iter().any(|&(key, _)| key == p as i32))
            .ok_or_else(|| invalid("ambiguous fully specified tree event"))?;
        for &phone in std::iter::once(&0).chain(phones) {
            event.push((position as i32, phone));
            pdf_pairs(tree, phones, classes, event, pairs)?;
            event.pop();
        }
    }
    Ok(())
}

pub(crate) fn transition_tuples(
    tree: &Tree,
    topo: &Topology,
) -> PyResult<Vec<(i32, i32, i32, i32)>> {
    let phones: Vec<_> = topo.classes_per_phone().into_keys().collect();
    let mut tuples = Vec::new();
    for &phone in &phones {
        let mut event = vec![(-1, 0), (tree.central as i32, phone)];
        for (i, state) in topo
            .states(phone)
            .iter()
            .enumerate()
            .filter(|(_, s)| s.forward >= 0)
        {
            let mut pairs = BTreeSet::new();
            pdf_pairs(
                tree,
                &phones,
                (state.forward, state.self_loop),
                &mut event,
                &mut pairs,
            )?;
            tuples.extend(pairs.into_iter().map(|(f, l)| (phone, i as i32, f, l)));
        }
    }
    Ok(tuples)
}

#[pyfunction]
pub(super) fn _tdnn_tree_transitions<'py>(
    py: Python<'py>,
    tree: &[u8],
    topology: &str,
    binary: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let tree = Tree::read(tree)?;
    let topo = Topology::read(topology)?;
    let tuples = transition_tuples(&tree, &topo)?;
    let mut out = Output::new(binary);
    topo.write_transitions(&mut out, topology, &tuples)?;
    Ok(PyBytes::new(py, &out.bytes))
}
