"""The opt-in native alignment must preserve exhaustive Viterbi results."""
import math
from types import SimpleNamespace

import pytest

from kaldi_rust import _native, codeswitch
from test_mfa_align import make_model


@pytest.fixture
def hmm(tmp_path):
    make_model(tmp_path)
    return _native._PronunciationHmm((tmp_path / 'tree').read_bytes(),
                                     (tmp_path / 'final.mdl').read_bytes())


FST = '0 0 1 0 0.1\n0 1 2 0\n1 1 3 0\n1'


@pytest.mark.parametrize('count', [1, 31, 32, 33, 64, 65, 257])
def test_native_path_matches_scores_and_search(hmm, count):
    features = [[math.sin(t + i) for i in range(39)] for t in range(count)]
    pdfs = [2, 0, 1]
    columns = [1, 2, 0]
    expected = _native.viterbi_align(FST, columns, hmm.scores(features, pdfs),
                                     acoustic_scale=0.1, beam=math.inf)
    for threads in [1, 2, 4]:
        assert hmm.align_frames(features, pdfs, FST, columns, 0.1, threads) == expected


def test_native_rejects_bad_inputs_before_search(hmm):
    frames = [[0.] * 39]
    for workers in [0, 33]:
        with pytest.raises(ValueError):
            hmm.align_frames(frames, [0], FST, [0]*3, 0.1, workers)
    with pytest.raises(ValueError, match='column'):
        hmm.align_frames(frames, [0], FST, [0, 1, 0], 0.1, 1)
    with pytest.raises(ValueError, match='pdf'):
        hmm.align_frames(frames, [99999], FST, [0]*3, 0.1, 2)
    with pytest.raises(ValueError, match='dimension'):
        hmm.align_frames(frames * 100 + [[0.]], [0], FST, [0]*3, 0.1, 2)


@pytest.mark.parametrize('opts', [
    {'acoustic_threads': True}, {'acoustic_threads': 1.5}, {'acoustic_threads': 0},
    {'acoustic_threads': 2, 'score_candidates': True},
    {'acoustic_threads': 2, 'en_frame_bias': 1.0},
    {'acoustic_threads': 2, 'detect_quiet_pauses': True},
])
def test_unsupported_options_are_never_ignored(opts):
    kwargs = dict(score_candidates=False)
    kwargs.update(opts)
    with pytest.raises(ValueError, match='acoustic_threads'):
        codeswitch._align_recording('unused.wav', [{'word': 'one', 'lang': 'en'}],
                                    language_models={'en': SimpleNamespace()}, entries={}, **kwargs)


@pytest.mark.parametrize('enabled', [False, True])
def test_session_span_cache_opt_out(monkeypatch, enabled):
    monkeypatch.setattr(codeswitch, 'LanguageModel', lambda *_: object())
    words = [{'lang': 'en', 'word': 'read'}]
    with codeswitch.alignment_session(words, {'en': 'model.zip'}, g2p_engine='g2p_en',
                                      cache_spans=enabled) as align:
        assert align.keywords['span_cache'] == ({} if enabled else None)
