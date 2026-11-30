"""Compile fixed-transcript alignment graphs with MFA's lexicon and Rust HMM expansion."""
import logging
from pathlib import Path

from _kalpy.fstext import VectorFst
from kalpy.decoder.training_graphs import TrainingGraphCompiler

from . import _native

logger = logging.getLogger("kalpy.graphs")


class _FixedTranscriptGraphs:
    """The text-graph interface used by Kalpy's single and batch archive writers."""

    def __init__(self, tree_path, model_path, lexicon_fst, disambiguation, options):
        self._compiler = _native._TrainingGraphCompiler(
            Path(tree_path).read_bytes(), Path(model_path).read_bytes(),
            lexicon_fst.write_to_string(), disambiguation,
            (options.transition_scale, options.self_loop_scale), options.rm_eps,
        )
        self.reorder = options.reorder

    def CompileGraphFromText(self, word_ids):
        data = self._compiler.compile(word_ids, self.reorder)
        return VectorFst() if data is None else VectorFst.from_string(data)

    def CompileGraphsFromText(self, transcripts):
        graphs = [self.CompileGraphFromText(words) for words in transcripts]
        logger.debug("Compiled %d fixed-transcript graphs with Rust", len(graphs))
        return graphs


class RustTrainingGraphCompiler(TrainingGraphCompiler):
    """Keep Kalpy's OOV lookup, batch progress, archive writing and CTM model."""

    def __init__(self, model_path, tree_path, lexicon_compiler, *args, **kwargs):
        super().__init__(model_path, tree_path, lexicon_compiler, *args, **kwargs)
        disambiguation = (lexicon_compiler.disambiguation_symbols
                          if lexicon_compiler.disambiguation else [])
        self._compiler = _FixedTranscriptGraphs(
            tree_path, model_path, self._kaldi_fst, disambiguation, self.options,
        )

    def generate_utterance_graph(self, transcript, interjection_words=None, cutoff_pattern=None):
        raise ValueError("Rust MFA graph compilation requires a fixed transcript. "
                         "Optional interjections and cutoff-word graphs are unsupported.")
