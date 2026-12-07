mod align_cli;
mod arpa;
mod chain_example_tools;
mod chain_graph;
mod chain_objective;
mod chain_phone_lm;
mod chain_supervision;
mod const_arpa;
mod const_arpa_scoring;
mod decoder;
mod determinize_star;
mod equal_align;
mod feat;
mod feature_archive;
mod feature_tools;
mod fmllr;
mod fst_compile;
mod fst_print;
mod fst_tools;
mod fst_validation;
mod gmm;
mod gop;
mod gpost;
mod graph_eps;
mod graph_tools;
mod hclg;
mod ivector;
mod kaldi_random;
mod lattice;
mod lattice_decode;
mod lattice_determinize;
mod lattice_eval;
mod lattice_lm;
mod lattice_oracle;
mod lattice_phones;
mod lattice_prune;
mod lattice_rescore;
mod lda;
mod lda_training;
mod lexicon_fst;
mod matrix;
mod mllt;
mod mono;
mod online_cmvn;
mod nnet_decode;
mod phone_alignment;
mod nnet_init;
mod pitch;
mod posterior_tools;
mod pronunciation_hmm;
mod tdnn;
mod train_graph;
mod train_graph_model;
mod training;
mod transforms;
mod transition_io;
mod tree_build;
mod tree_cluster;
mod tree_init;
mod tree_init_alignment;
mod tree_questions;
mod tree_stats;
mod vector_tools;
mod viterbi;
mod wer;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io;
use std::path::PathBuf;

fn python_error(error: io::Error) -> PyErr {
    match error.kind() {
        io::ErrorKind::InvalidData => PyValueError::new_err(error.to_string()),
        io::ErrorKind::UnexpectedEof => PyValueError::new_err("truncated Kaldi matrix"),
        _ => error.into(),
    }
}

/// Read a standalone little-endian Kaldi FM or DM matrix into a list of rows.
#[pyfunction]
fn read_matrix(py: Python<'_>, path: PathBuf) -> PyResult<Vec<Vec<f64>>> {
    py.detach(|| matrix::read(&path)).map_err(python_error)
}

/// Write a rectangular sequence of rows as a standalone Kaldi binary matrix.
///
/// The default FM encoding rounds each value to float32. Set double_precision=True
/// to preserve Python float precision using Kaldi's DM encoding.
#[pyfunction(signature = (path, rows, *, double_precision=false))]
fn write_matrix(
    py: Python<'_>,
    path: PathBuf,
    rows: Vec<Vec<f64>>,
    double_precision: bool,
) -> PyResult<()> {
    py.detach(|| matrix::write(&path, &rows, double_precision))
        .map_err(python_error)
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(nnet_init::init_nnet_component, module)?)?;
    module.add_function(wrap_pyfunction!(chain_phone_lm::chain_phone_lm, module)?)?;
    module.add_function(wrap_pyfunction!(chain_supervision::make_chain_supervision, module)?)?;
    module.add_function(wrap_pyfunction!(chain_graph::build_chain_den_fst, module)?)?;
    module.add_function(wrap_pyfunction!(
        chain_graph::chain_denominator_parts,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        chain_graph::chain_normalization_fst,
        module
    )?)?;
    module.add_class::<nnet_decode::_MappedLatticeDecoder>()?;
    chain_example_tools::register(module)?;
    tdnn::register(module)?;
    gmm::register(module)?;
    module.add_function(wrap_pyfunction!(transition_io::copy_tree, module)?)?;
    module.add_function(wrap_pyfunction!(
        transition_io::copy_transition_model,
        module
    )?)?;
    module.add_class::<gop::GopComputer>()?;
    module.add_class::<gpost::GpostComputer>()?;
    lda::register(module)?;
    module.add_class::<lattice::KaldiLattice>()?;
    module.add_function(wrap_pyfunction!(lattice_oracle::lattice_oracle, module)?)?;
    module.add_class::<lattice_lm::LatticeTransitions>()?;
    module.add_class::<lattice_lm::ComposeFst>()?;
    lda_training::register(module)?;
    module.add_function(wrap_pyfunction!(equal_align::equal_alignment, module)?)?;
    mono::register(module)?;
    online_cmvn::register(module)?;
    ivector::register(module)?;
    module.add_class::<fmllr::FmllrStats>()?;
    module.add_class::<mllt::MlltStats>()?;
    module.add_function(wrap_pyfunction!(mllt::compose_transforms, module)?)?;
    module.add_function(wrap_pyfunction!(tree_build::build_tree, module)?)?;
    module.add_function(wrap_pyfunction!(tree_init::initialize_tree_model, module)?)?;
    module.add_class::<tree_init_alignment::AlignmentConverter>()?;
    module.add_function(wrap_pyfunction!(tree_cluster::cluster_phones, module)?)?;
    module.add_function(wrap_pyfunction!(tree_questions::compile_questions, module)?)?;
    module.add_class::<train_graph::TrainingGraphCompiler>()?;
    feat::register(module)?;
    arpa::register(module)?;
    const_arpa::register(module)?;
    module.add_class::<const_arpa_scoring::ConstArpaLm>()?;
    module.add_class::<decoder::_GmmDecoder>()?;
    align_cli::register(module)?;
    module.add_class::<pronunciation_hmm::PronunciationHmm>()?;
    module.add_class::<training::GmmAccumulators>()?;
    module.add_class::<tree_stats::TreeStats>()?;
    module.add_class::<tree_stats::TreeStatsOptions>()?;
    module.add_function(wrap_pyfunction!(training::update_transitions, module)?)?;
    module.add_class::<phone_alignment::TransitionModel>()?;
    feature_archive::register(module)?;
    feature_tools::register(module)?;
    vector_tools::register(module)?;
    posterior_tools::register(module)?;
    pitch::register(module)?;
    fst_tools::register(module)?;
    fst_validation::register(module)?;
    module.add_function(wrap_pyfunction!(fst_compile::fst_compile, module)?)?;
    module.add_function(wrap_pyfunction!(fst_print::fst_print, module)?)?;
    module.add_function(wrap_pyfunction!(fst_print::fst_project, module)?)?;
    graph_tools::register(module)?;
    module.add_function(wrap_pyfunction!(hclg::build_hclg, module)?)?;
    module.add_function(wrap_pyfunction!(lexicon_fst::build_lexicon_fst, module)?)?;
    determinize_star::register(module)?;
    train_graph::hmm_graph_tools::register(module)?;
    module.add_function(wrap_pyfunction!(lattice_eval::lattice_rescale, module)?)?;
    module.add_function(wrap_pyfunction!(lattice_eval::lattice_depth, module)?)?;
    module.add_function(wrap_pyfunction!(graph_eps::fst_rm_eps_local, module)?)?;
    module.add_function(wrap_pyfunction!(transforms::add_deltas, module)?)?;
    module.add_function(wrap_pyfunction!(transforms::apply_cmvn, module)?)?;
    viterbi::register(module)?;
    module.add_function(wrap_pyfunction!(wer::word_errors, module)?)?;
    module.add_function(wrap_pyfunction!(wer::_align_words, module)?)?;
    module.add_function(wrap_pyfunction!(wer::_bootstrap_wer, module)?)?;
    module.add_function(wrap_pyfunction!(read_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(write_matrix, module)?)?;
    Ok(())
}
