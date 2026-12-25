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


def test_shared_hmm_content_and_lifetime(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    calls = []

    def build(tree, model):
        calls.append((tree, model))
        if model == b'bad':
            raise ValueError('invalid model')
        return object()

    monkeypatch.setattr(_native, '_PronunciationHmm', build)
    cache = codeswitch.HmmCache()
    with ThreadPoolExecutor(max_workers=4) as workers:
        loaded = list(workers.map(lambda _: cache._load(b'tree', b'weights'), range(16)))
    assert calls == [(b'tree', b'weights')]
    assert all(model is loaded[0] for model in loaded)
    assert cache._load(b'other', b'weights') is not loaded[0]
    assert cache._load(b'tree', b'other') is not loaded[0]
    assert codeswitch.HmmCache()._load(b'tree', b'weights') is not loaded[0]
    for _ in range(2):
        with pytest.raises(ValueError, match='invalid model'):
            cache._load(b'tree', b'bad')


def test_parallel_sessions_share_only_frozen_hmm(monkeypatch, hmm):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    monkeypatch.setattr(_native, '_PronunciationHmm', lambda *_: hmm)
    cache = codeswitch.HmmCache()

    def bank(path, root, *, hmm_cache):
        return SimpleNamespace(hmm=hmm_cache._load(b'tree', b'weights'))

    monkeypatch.setattr(codeswitch, 'LanguageModel', bank)
    words = [{'lang': 'en', 'word': 'read'}]
    with ExitStack() as stack:
        sessions = [stack.enter_context(codeswitch.alignment_session(
            words, {'en': 'model.zip'}, g2p_engine='g2p_en', cache_spans=False,
            hmm_cache=cache)) for _ in range(4)]
        banks = [s.keywords['language_models']['en'] for s in sessions]
        assert len({id(b) for b in banks}) == 4
        assert len({id(s.keywords['phone_model_cache']) for s in sessions}) == 4
        assert all(b.hmm is hmm for b in banks)
        assert all(s.keywords['span_cache'] is None for s in sessions)

        def decode(i):
            frames = [[math.sin(t + i + j) for j in range(39)] for t in range(128 + i)]
            return banks[i].hmm.align_frames(frames, [0, 1, 2], FST, [0, 1, 2], 0.1, 2)

        expected = [decode(i) for i in range(4)]
        with ThreadPoolExecutor(max_workers=4) as workers:
            assert list(workers.map(decode, range(4))) == expected


@pytest.mark.parametrize('count', [1, 255, 256, 257, 513, 1030])
def test_buffer_matches_exhaustive_alignment_across_tiles(hmm, count):
    from array import array

    data = array('f', (math.sin(i + t) for t in range(count) for i in range(39)))
    rows = [data[i:i + 39].tolist() for i in range(0, len(data), 39)]
    pdfs, columns = [2, 0, 1], [1, 2, 0]
    expected = _native.viterbi_align(FST, columns, hmm.scores(rows, pdfs),
                                     acoustic_scale=0.1, beam=math.inf)
    for threads in (1, 2, 4):
        assert hmm.align_buffer(data.tobytes(), 39, pdfs, FST, columns, 0.1, threads) == expected


@pytest.mark.parametrize('tid', [65535, 65536])
def test_buffer_preserves_wide_ids_and_epsilon_paths(hmm, tid):
    fst = f'0 1 0 3\n1 1 {tid} 5\n1 2 0 1\n2'
    path, _ = hmm.align_buffer(bytes(39 * 4 * 257), 39, [0], fst, [0] * tid, 0.1, 1)
    assert path == [tid] * 257


@pytest.mark.parametrize('data,dim', [(b'', 39), (bytes(156), 0), (bytes(155), 39),
                                       (bytes(152), 38), (bytes(156) + b'\xff' * 156, 39)])
def test_invalid_feature_buffers(hmm, data, dim):
    with pytest.raises(ValueError):
        hmm.align_buffer(data, dim, [0], FST, [0]*3, 0.1, 1)


def test_sparse_hash_collisions_keep_first_bucket_tie_order(hmm):
    # Intern states in numeric order. Only three are active after one frame.
    # States 1 and 1001 share a bucket, so 1001 must precede 2 on a tie.
    lines = ['0 1 1 0', '0 2 2 0']
    lines.extend(f'{i} Infinity' for i in range(3, 1001))
    lines.extend(['0 1001 3 0', '1001', '2'])
    fst = '\n'.join(lines)
    path, _ = hmm.align_buffer(bytes(156), 39, [0], fst, [0]*3, 0.1, 1)
    assert path == [3]
