from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from kaldi_rust.codeswitch import _viterbi_scores


def _bank(snip_edges=None):
    if snip_edges is None:
        return SimpleNamespace()
    return SimpleNamespace(archive=SimpleNamespace(mfcc_options={"snip_edges": snip_edges}))


def test_mixed_shift_invariance_raw_preserved_and_bias_after_center():
    en_bank = _bank(True)
    banks = {"en": en_bank, "en_alt": en_bank, "ko": _bank(False)}
    cols = {("en", 0): 0, ("en_alt", 1): 1, ("ko", 0): 2, ("ko", 1): 3}
    raw = np.array([[-10.0, -12.0, -50.0, -52.0], [-8.0, -11.0, -40.0, -45.0], [-14.0, -9.0, -46.0, -42.0]])
    snap = raw.copy()
    base = _viterbi_scores(raw, cols, banks)
    assert base is not raw and np.array_equal(raw, snap)
    np.testing.assert_allclose(base, np.column_stack([raw[:, :2] + 9.0, raw[:, 2:] + 42.0]))
    shifted = np.column_stack([raw[:, :2] + 17.5, raw[:, 2:] - 23.0])
    np.testing.assert_allclose(_viterbi_scores(shifted, cols, banks), base)
    biased = _viterbi_scores(raw, cols, banks, en_frame_bias=1.5)
    np.testing.assert_allclose(biased[:, [0]], base[:, [0]] + 1.5)
    np.testing.assert_allclose(biased[:, 1:], base[:, 1:])
    assert np.array_equal(raw, snap)


def test_homogeneous_no_bias_identity():
    raw = np.array([[-3.0, -7.0], [-4.0, -6.0]])
    cols = {("en", 0): 0, ("fr", 0): 1}
    assert _viterbi_scores(raw, cols, {"en": _bank(True), "fr": _bank(True)}) is raw
    assert _viterbi_scores(raw, cols, {"en": _bank(), "fr": _bank(False)}) is raw


def test_homogeneous_with_bias():
    raw = np.array([[-10.0, -40.0], [-12.0, -42.0]])
    snap = raw.copy()
    out = _viterbi_scores(raw, {("en", 0): 0, ("fr", 0): 1}, {"en": _bank(False), "fr": _bank(False)}, en_frame_bias=2.5)
    assert out is not raw and np.array_equal(raw, snap)
    np.testing.assert_allclose(out, np.array([[-7.5, -40.0], [-9.5, -42.0]]))


def test_mixed_unreachable_neg_inf_preserved():
    banks = {"en": _bank(True), "ko": _bank(False)}
    cols = {("en", 0): 0, ("en", 1): 1, ("ko", 0): 2}
    raw = np.array([[-np.inf, -np.inf, -np.inf], [-10.0, -np.inf, -np.inf], [-6.0, -8.0, -np.inf]])
    out = _viterbi_scores(raw, cols, banks, en_frame_bias=1.0)
    expected = np.array([[-np.inf, -np.inf, -np.inf], [-1.0, -np.inf, -np.inf], [3.0, 1.0, -np.inf]])
    np.testing.assert_allclose(out, expected)
