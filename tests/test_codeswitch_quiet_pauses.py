import math
from types import SimpleNamespace

import pytest

np = pytest.importorskip('numpy')

from kaldi_rust.codeswitch import TraceLabel, _quiet_pause_scores


def _graph(pairs):
    return SimpleNamespace(
        pdf_columns=[col for col, _ in pairs],
        labels=[TraceLabel(word, 0, 0, 'sil' if word is None else 'a', 'en', (0, 0)) for _, word in pairs],
    )


def _wave_with_gap(quiet_frames, total_frames=80, start=30):
    wave = np.full(total_frames * 160, 0.5, dtype=np.float64)
    wave[start * 160:(start + quiet_frames) * 160] = 0.001
    return wave


def test_sustained_quiet_run_prefers_silence_and_keeps_raw_immutable():
    raw = np.tile(np.array([-2.0, -5.0, -7.0]), (80, 1))
    raw[40, 2] = -math.inf
    raw[41, 1:] = -math.inf
    snapshot = raw.copy()
    graph = _graph([(0, 0), (1, None), (2, None)])

    out = _quiet_pause_scores(raw, _wave_with_gap(25), 0.01, graph, acoustic_scale=0.1)

    assert out is not raw
    assert np.array_equal(raw, snapshot)
    assert np.array_equal(out[:30], raw[:30])
    assert np.array_equal(out[55:], raw[55:])
    margin = math.log(2.0) / 0.1
    assert out[35, 0] == pytest.approx(-2.0)
    assert out[35, 1] == pytest.approx(-2.0 + margin)
    assert out[35, 2] == pytest.approx(-4.0 + margin)
    assert out[40, 1] == pytest.approx(-2.0 + margin)
    assert out[40, 2] == -math.inf
    assert np.all(out[41, 1:] == -math.inf)
    assert not np.isnan(out).any()


def test_short_gap_and_flat_noise_do_not_boost():
    raw = np.tile(np.array([-2.0, -5.0]), (80, 1))
    graph = _graph([(0, 0), (1, None)])
    assert _quiet_pause_scores(raw, _wave_with_gap(19), 0.01, graph, acoustic_scale=0.1) is raw
    flat_noise = np.random.default_rng(0).uniform(-0.02, 0.02, 80 * 160)
    assert _quiet_pause_scores(raw, flat_noise, 0.01, graph, acoustic_scale=0.1) is raw
    assert _quiet_pause_scores(raw, np.array([]), 0.01, graph, acoustic_scale=0.1) is raw


def test_shared_pdf_excluded_from_silence_boost():
    raw = np.tile(np.array([-2.0, -1.0, -6.0]), (80, 1))
    wave = _wave_with_gap(25)
    mixed = _graph([(0, 0), (1, 0), (1, None), (2, None)])
    out = _quiet_pause_scores(raw, wave, 0.01, mixed, acoustic_scale=0.1)
    assert np.array_equal(out[:, :2], raw[:, :2])
    assert out[35, 2] == pytest.approx(-1.0 + math.log(2.0) / 0.1)
    all_shared = _graph([(0, 0), (1, 0), (1, None)])
    assert _quiet_pause_scores(raw, wave, 0.01, all_shared, acoustic_scale=0.1) is raw
