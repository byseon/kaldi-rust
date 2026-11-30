//! OpenFst utilities used when Kaldi validates a prepared language directory.
use crate::fst_tools::{load_vector, save_vector, VECTOR_HEADER};
use crate::train_graph_model::invalid;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustfst::algorithms::randgen::{randgen_with_config, RandGenConfig, UniformTrSelector};
use rustfst::fst_properties::FstProperties;
use rustfst::prelude::*;

#[pyfunction]
pub(crate) fn fst_summary(py: Python<'_>, data: &[u8]) -> PyResult<String> {
    py.detach(|| {
        let (mut graph, _) = load_vector(data)?;
        let props = graph.compute_and_update_properties_all().map_err(invalid)?;
        let mut arcs = 0;
        let mut finals = 0;
        let mut input_eps = 0;
        let mut output_eps = 0;
        let mut eps = 0;
        for state in graph.states_iter() {
            finals += usize::from(graph.is_final(state).map_err(invalid)?);
            for arc in graph.get_trs(state).map_err(invalid)?.trs() {
                arcs += 1;
                input_eps += usize::from(arc.ilabel == 0);
                output_eps += usize::from(arc.olabel == 0);
                eps += usize::from(arc.ilabel == 0 && arc.olabel == 0);
            }
        }
        let fst_type = if data.starts_with(VECTOR_HEADER) {
            "vector"
        } else {
            "const"
        };
        let mut fields = vec![
            ("fst type", fst_type.to_string()),
            ("arc type", "standard".to_string()),
            ("# of states", graph.num_states().to_string()),
            ("# of arcs", arcs.to_string()),
            (
                "initial state",
                graph.start().map_or(-1, i64::from).to_string(),
            ),
            ("# of final states", finals.to_string()),
            ("# of input/output epsilons", eps.to_string()),
            ("# of input epsilons", input_eps.to_string()),
            ("# of output epsilons", output_eps.to_string()),
        ];
        for (name, bit) in [
            ("acceptor", FstProperties::ACCEPTOR),
            ("input deterministic", FstProperties::I_DETERMINISTIC),
            ("output deterministic", FstProperties::O_DETERMINISTIC),
            ("input/output epsilons", FstProperties::EPSILONS),
            ("input epsilons", FstProperties::I_EPSILONS),
            ("output epsilons", FstProperties::O_EPSILONS),
            ("input label sorted", FstProperties::I_LABEL_SORTED),
            ("output label sorted", FstProperties::O_LABEL_SORTED),
            ("weighted", FstProperties::WEIGHTED),
            ("cyclic", FstProperties::CYCLIC),
            ("cyclic at initial state", FstProperties::INITIAL_CYCLIC),
            ("top sorted", FstProperties::TOP_SORTED),
            ("accessible", FstProperties::ACCESSIBLE),
            ("coaccessible", FstProperties::COACCESSIBLE),
            ("string", FstProperties::STRING),
            ("weighted cycles", FstProperties::WEIGHTED_CYCLES),
        ] {
            fields.push((name, if props.contains(bit) { "y" } else { "n" }.into()));
        }
        Ok(fields
            .into_iter()
            .map(|(k, v)| format!("{k:50}{v}\n"))
            .collect())
    })
}

#[pyfunction]
pub(crate) fn fst_rm_epsilon(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyBytes>> {
    let out = py.detach(|| {
        let (mut graph, tables) = load_vector(data)?;
        rm_epsilon::rm_epsilon(&mut graph).map_err(invalid)?;
        save_vector(&graph, tables)
    })?;
    Ok(PyBytes::new(py, &out).unbind())
}

#[pyfunction]
pub(crate) fn fst_top_sort(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyBytes>> {
    let out = py.detach(|| {
        let (mut graph, tables) = load_vector(data)?;
        top_sort(&mut graph).map_err(invalid)?;
        save_vector(&graph, tables)
    })?;
    Ok(PyBytes::new(py, &out).unbind())
}

#[pyfunction]
pub(crate) fn fst_random_paths(
    py: Python<'_>,
    data: &[u8],
    seed: Option<u64>,
    npath: usize,
    max_length: usize,
    weighted: bool,
    remove_total_weight: bool,
) -> PyResult<Py<PyBytes>> {
    let out = py.detach(|| {
        let (graph, tables) = load_vector(data)?;
        let selector = seed.map_or_else(UniformTrSelector::new, UniformTrSelector::from_seed);
        let config = RandGenConfig::new(selector)
            .with_npath(npath)
            .with_max_length(max_length)
            .with_weighted(weighted)
            .with_remove_total_weight(remove_total_weight);
        let sample: VectorFst<TropicalWeight> =
            randgen_with_config(&graph, config).map_err(invalid)?;
        save_vector(&sample, tables)
    })?;
    Ok(PyBytes::new(py, &out).unbind())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fst_summary, module)?)?;
    module.add_function(wrap_pyfunction!(fst_rm_epsilon, module)?)?;
    module.add_function(wrap_pyfunction!(fst_top_sort, module)?)?;
    module.add_function(wrap_pyfunction!(fst_random_paths, module)?)?;
    Ok(())
}
