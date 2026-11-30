//! Initialize a context-dependent diagonal GMM-HMM from tree-building statistics.
use crate::mono::{write_gaussian, Output, Topology};
use crate::train_graph_model::{invalid, Tree};
use crate::tree_stats::{GaussianStats, TreeStats};
use pyo3::{prelude::*, types::PyBytes};

impl GaussianStats {
    fn write(&self, out: &mut Output, floor: f32) {
        let scale = 1.0 / self.weight as f32;
        let mut inverse = Vec::with_capacity(self.first.len());
        let mut mean_inverse = Vec::with_capacity(self.first.len());
        for (&first, &second) in self.first.iter().zip(&self.second) {
            let mean = first as f32 * scale;
            let variance = (-mean).mul_add(mean, second as f32 * scale);
            let precision = variance.max(floor).recip();
            inverse.push(precision);
            mean_inverse.push(mean * precision);
        }
        write_gaussian(out, &mean_inverse, &inverse);
    }
}

#[pyfunction]
pub(crate) fn initialize_tree_model(
    py: Python<'_>,
    tree: &[u8],
    statistics: &[u8],
    topology: &str,
    var_floor: f32,
    binary: bool,
) -> PyResult<(Py<PyBytes>, Py<PyBytes>)> {
    if !var_floor.is_finite() || var_floor <= 0.0 {
        return Err(invalid("expected positive finite variance floor"));
    }
    let tree = Tree::read(tree)?;
    let topo = Topology::read(topology)?;
    let n = tree
        .possible_pdfs(&[])
        .last()
        .copied()
        .ok_or_else(|| invalid("tree contains no PDFs"))?
        + 1;
    let mut tuples = Vec::new();
    for (phone, _) in topo.classes_per_phone() {
        for (s, state) in topo
            .states(phone)
            .iter()
            .enumerate()
            .filter(|(_, s)| s.forward >= 0)
        {
            if state.forward != state.self_loop {
                return Err(invalid(
                    "tree initialization requires shared forward and self-loop pdf classes",
                ));
            }
            for pdf in tree.possible_pdfs(&[(-1, state.forward), (tree.central as i32, phone)]) {
                tuples.push((phone, s as i32, pdf as i32, pdf as i32));
            }
        }
    }
    let stats = TreeStats::from_bytes(statistics)?;
    let zero = stats
        .entries
        .values()
        .next()
        .ok_or_else(|| invalid("empty tree statistics"))?
        .zero();
    let dim = zero.first.len();
    if dim == 0 {
        return Err(invalid("empty tree statistics dimension"));
    }
    let mut leaves = vec![zero.clone(); n];
    for (event, s) in stats.entries {
        if s.first.len() != dim {
            return Err(invalid("inconsistent tree statistics dimension"));
        }
        leaves[tree.map_event(&event)?].combine(&s, 1.0);
    }
    let mut global = zero;
    for leaf in &leaves {
        global.combine(leaf, 1.0);
    }
    if global.weight <= 0.0 {
        return Err(invalid("tree statistics have zero count"));
    }
    let mut out = Output::new(binary);
    topo.write_transitions(&mut out, topology, &tuples)?;
    out.token("<DIMENSION>");
    out.int(dim as i32);
    out.token("<NUMPDFS>");
    out.int(n as i32);
    let mut occs = Output::new(binary);
    occs.dense(
        &leaves.iter().map(|s| s.weight as f32).collect::<Vec<_>>(),
        false,
    );
    for leaf in &leaves {
        let source = if leaf.weight > 0.0 { leaf } else { &global };
        source.write(&mut out, var_floor);
    }
    Ok((
        PyBytes::new(py, &out.bytes).unbind(),
        PyBytes::new(py, &occs.bytes).unbind(),
    ))
}
