"""Align one transcribed recording with MFA's lexicon and a Rust acoustic decoder."""
import argparse
import sys
from pathlib import Path
import tempfile

from . import _native


def _chain_scores(model, segment, stats_path):
    """Use the 13-coefficient, 10 ms, variance-normalized mini LibriSpeech recipe."""
    if model.input_dim != 13:
        raise ValueError(f"the mini LibriSpeech MFCC recipe requires 13 inputs, got {model.input_dim}")
    features = _native.compute_mfcc(segment.kaldi_wave.tolist(), 16000)
    if not features:
        raise ValueError("the recording is too short for a 25 ms MFCC frame")
    if stats_path is None:
        acc = _native._CmvnAccumulator()
        acc.accumulate(_native._encode_feature_matrix(features, False, False, 1))
        stats = acc.stats()
    else:
        stats = _native.read_matrix(stats_path)
    return model.scores(_native.apply_cmvn(features, stats, norm_vars=True))


def _normalize(text, lexicon):
    from montreal_forced_aligner.dictionary.mixins import (
        DEFAULT_BRACKETS, DEFAULT_CLITIC_MARKERS, DEFAULT_COMPOUND_MARKERS,
        DEFAULT_PUNCTUATION, DEFAULT_WORD_BREAK_MARKERS,
    )
    from montreal_forced_aligner.online.alignment import tokenize_utterance_text
    from montreal_forced_aligner.tokenization.simple import SimpleTokenizer

    tokenizer = SimpleTokenizer(
        word_table=lexicon.word_table, word_break_markers=DEFAULT_WORD_BREAK_MARKERS,
        punctuation=DEFAULT_PUNCTUATION, clitic_markers=DEFAULT_CLITIC_MARKERS,
        compound_markers=DEFAULT_COMPOUND_MARKERS, brackets=DEFAULT_BRACKETS,
    )
    normalized = tokenize_utterance_text(text, lexicon, tokenizer)
    if not normalized.strip():
        raise ValueError("the transcript contains no alignable words")
    return normalized


def align_one(audio, transcript, dictionary, acoustic_model, output, *, chain_model=None,
              cmvn_stats=None, acoustic_scale=None, beam=10.0, retry_beam=40.0,
              transition_scale=1.0, self_loop_scale=0.1):
    """Align a single recording with a plain-text transcript and export a two-tier TextGrid.

    With a raw chain TDNN, acoustic_model supplies its matching tree, transition
    model and phone IDs. The optional CMVN statistics are a standalone Kaldi matrix.
    """
    from kalpy.data import Segment
    from .mfa_graph import RustTrainingGraphCompiler
    from kalpy.gmm.data import Alignment
    from kalpy.utterance import Utterance
    from montreal_forced_aligner.models import AcousticModel

    if cmvn_stats is not None and chain_model is None:
        raise ValueError("--cmvn-stats requires --chain-model")
    audio = Path(audio)
    segment = Segment(audio)
    # MFA extracts ZIP models into a directory keyed by the model basename.
    # Isolate this call so simultaneous users of the same archive are independent.
    with tempfile.TemporaryDirectory() as directory:
        model = AcousticModel(Path(acoustic_model), root_directory=Path(directory))
        model.validate_directory()
        parameters = model.parameters
        lexicon = model.lexicon_compiler
        lexicon.load_pronunciations(Path(dictionary))
        if parameters['non_silence_phones']:
            inventory = parameters['non_silence_phones'] | {lexicon.silence_phone, lexicon.oov_phone}
            dictionary_phones = {p for pron in lexicon.pronunciations for p in pron.pronunciation.split()}
            unknown = dictionary_phones - inventory
            if unknown:
                raise ValueError('dictionary phones missing from acoustic model: ' + ', '.join(sorted(unknown)))
        lexicon.create_fsts()
        text = _normalize(Path(transcript).read_text(encoding='utf-8'), lexicon)
        path = model.alignment_model_path if chain_model is None else model.model_path
        compiler = RustTrainingGraphCompiler(path, model.tree_path, lexicon)
        graph = compiler.compile_fst(text)
        if graph is None:
            raise ValueError('MFA could not compile a graph for the transcript')
        if chain_model is None:
            decoder = _native._AlignmentModel(path.read_bytes(), transition_scale, self_loop_scale)
            features = Utterance(segment, text).generate_features(model).numpy().tolist()
            frame_shift = model.mfcc_computer.frame_shift
            default_scale = 0.1
        else:
            network = _native.ChainTdnn.load(chain_model)
            if network.num_pdfs != compiler.transition_model.NumPdfs():
                raise ValueError('chain output dimension disagrees with the MFA transition model')
            decoder = _native._MappedAligner(path.read_bytes(), transition_scale, self_loop_scale)
            features = _chain_scores(network, segment, cmvn_stats)
            frame_shift = 0.01
            default_scale = 1.0
        matrix = _native._encode_feature_matrix(features, False, False, 1)
        scale = default_scale if acoustic_scale is None else acoustic_scale
        result = decoder.align_with_words(graph.write_to_string(), matrix, scale, beam, retry_beam)
        if result is None:
            raise ValueError(f"no complete alignment for {audio.name} at beams {beam} and {retry_beam}")
        transitions, words, score = result
        # Kalpy reports total path likelihood in units before acoustic scaling.
        alignment = Alignment(audio.stem, transitions, words, score / scale)
        phones = alignment.generate_ctm(compiler.transition_model, lexicon.phone_table, frame_shift)
        ctm = lexicon.phones_to_pronunciations(words, phones, transcription=False, text=text)
        ctm.update_utterance_boundaries(0, segment.end)
        ctm.likelihood = alignment.likelihood
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
            grid = Path(staging) / 'result.TextGrid'
            ctm.export_textgrid(grid, file_duration=segment.end, output_format='long_textgrid')
            grid.replace(destination)
        return ctm


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path)
    parser.add_argument('transcript', type=Path, help='plain-text transcript for one recording')
    parser.add_argument('dictionary', type=Path, help='MFA pronunciation dictionary')
    parser.add_argument('acoustic_model', type=Path, help='MFA acoustic archive or extracted directory')
    parser.add_argument('output', type=Path, help='output TextGrid')
    parser.add_argument('--chain-model', type=Path, help='matching mini LibriSpeech raw chain TDNN')
    parser.add_argument('--cmvn-stats', type=Path, help='speaker CMVN matrix (default: this recording)')
    parser.add_argument('--acoustic-scale', type=float, help='default 0.1 for GMM, 1.0 for chain')
    parser.add_argument('--beam', type=float, default=10.0)
    parser.add_argument('--retry-beam', type=float, default=40.0)
    parser.add_argument('--transition-scale', type=float, default=1.0)
    parser.add_argument('--self-loop-scale', type=float, default=0.1)
    args = parser.parse_args(argv)
    try:
        from .mfa_runtime import use_cli_runtime
        use_cli_runtime("kaldi_rust.mfa_align",
                        sys.argv[1:] if argv is None else argv)
        align_one(**vars(args))
    except ImportError as e:
        parser.exit(1, f'{parser.prog}: MFA 3.4.4 with Kalpy and Pynini is required ({e})\n')
    except (OSError, ValueError) as e:
        parser.exit(1, f'{parser.prog}: {e}\n')


if __name__ == '__main__':
    main()
