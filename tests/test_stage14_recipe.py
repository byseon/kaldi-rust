"""Focused unit and CLI tests for egs/gop_speechocean762/stage14.py."""

import csv
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("joblib")
pytest.importorskip("sklearn")
imblearn_over_sampling = pytest.importorskip("imblearn.over_sampling")

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

RandomOverSampler = imblearn_over_sampling.RandomOverSampler

STAGE14_PATH = Path(__file__).resolve().parents[1] / "egs" / "gop_speechocean762" / "stage14.py"


def _load_stage14():
    spec = importlib.util.spec_from_file_location("stage14", STAGE14_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage14 = _load_stage14()

# Deliberately unordered phones (K, B, AA) with imbalanced classes per phone
# so RandomOverSampler draws multiple samples per phone in sorted-phone order.
_TRAIN_ROWS = [
    # (utterance, speaker, phone, human_accuracy, gop)
    ("tr_u0", "spk_tr1", "K", 0.0, -6.2),
    ("tr_u0", "spk_tr1", "K", 0.1, -5.1),
    ("tr_u0", "spk_tr1", "K", 0.4, -4.3),
    ("tr_u0", "spk_tr1", "K", 1.8, -1.3),
    ("tr_u1", "spk_tr1", "K", 2.0, -1.0),
    ("tr_u1", "spk_tr1", "K", 2.0, -0.6),
    ("tr_u1", "spk_tr1", "K", 2.0, -0.3),
    ("tr_u1", "spk_tr1", "K", 2.0, -0.1),
    ("tr_u1", "spk_tr1", "B", 0.0, -5.8),
    ("tr_u1", "spk_tr1", "B", 0.3, -4.9),
    ("tr_u2", "spk_tr2", "B", 1.0, -2.8),
    ("tr_u2", "spk_tr2", "B", 1.1, -2.1),
    ("tr_u2", "spk_tr2", "B", 1.7, -1.1),
    ("tr_u2", "spk_tr2", "B", 1.9, -0.8),
    ("tr_u2", "spk_tr2", "B", 2.0, -0.6),
    ("tr_u2", "spk_tr2", "B", 2.0, -0.4),
    ("tr_u2", "spk_tr2", "B", 2.0, -0.2),
    ("tr_u2", "spk_tr2", "AA", 0.0, -6.0),
    ("tr_u3", "spk_tr2", "AA", 0.2, -5.2),
    ("tr_u3", "spk_tr2", "AA", 0.4, -4.5),
    ("tr_u3", "spk_tr2", "AA", 0.8, -3.0),
    ("tr_u3", "spk_tr2", "AA", 1.2, -2.4),
    ("tr_u3", "spk_tr2", "AA", 1.6, -1.2),
    ("tr_u3", "spk_tr2", "AA", 1.8, -0.9),
    ("tr_u3", "spk_tr2", "AA", 2.0, -0.7),
    ("tr_u3", "spk_tr2", "AA", 2.0, -0.5),
    ("tr_u3", "spk_tr2", "AA", 2.0, -0.3),
    ("tr_u3", "spk_tr2", "AA", 2.0, -0.1),
]

_TEST_ROWS = [
    ("te_u0", "spk_te1", "AA", 0.2, -5.0),
    ("te_u0", "spk_te1", "B", 1.0, -2.5),
    ("te_u0", "spk_te1", "K", 2.0, -0.4),
    ("te_u1", "spk_te1", "AA", 1.9, -0.6),
    ("te_u1", "spk_te1", "B", 0.1, -5.3),
    ("te_u1", "spk_te1", "K", 0.2, -4.8),
]

_PHONE_OFFSET = {"AA": 0.1, "B": 0.4, "K": 0.7}


def _write_npz(
    path: Path,
    rows: list[tuple[str, str, str, float, float]],
    *,
    include_labels: bool = True,
    include_optional: bool = True,
    label_override: np.ndarray | None = None,
) -> Path:
    per_utt_idx: dict[str, int] = {}
    keys, utts, spks, phones, labels, gops, feats = [], [], [], [], [], [], []
    wavs, starts, ends, utt_totals = [], [], [], []
    for utt, spk, ph, acc, gop in rows:
        idx = per_utt_idx.get(utt, 0)
        per_utt_idx[utt] = idx + 1
        keys.append(f"{utt}:0:{idx}")
        utts.append(utt)
        spks.append(spk)
        phones.append(ph)
        labels.append(acc)
        gops.append(gop)
        off = _PHONE_OFFSET[ph]
        feats.append([gop, gop * 0.5 + off, -gop * 0.25, off + 0.1 * idx])
        wavs.append(f"/synthetic/{spk}/{utt}.wav")
        starts.append(idx * 0.1)
        ends.append((idx + 1) * 0.1)
        utt_totals.append(1.5)
    arrays: dict[str, np.ndarray] = {
        "key": np.asarray(keys, dtype=str),
        "utterance": np.asarray(utts, dtype=str),
        "speaker": np.asarray(spks, dtype=str),
        "phone": np.asarray(phones, dtype=str),
        "gop": np.asarray(gops, dtype=np.float64),
        "features": np.asarray(feats, dtype=np.float64),
    }
    if include_labels:
        arrays["human_accuracy"] = (
            np.asarray(labels, dtype=np.float64) if label_override is None else label_override
        )
    if include_optional:
        arrays["wav"] = np.asarray(wavs, dtype=str)
        arrays["start"] = np.asarray(starts, dtype=np.float64)
        arrays["end"] = np.asarray(ends, dtype=np.float64)
        arrays["utterance_total"] = np.asarray(utt_totals, dtype=np.float64)
    np.savez(path, **arrays)
    return path


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def test_reproducible_fit_and_predict_cli(tmp_path: Path) -> None:
    train_npz = _write_npz(tmp_path / "train.npz", _TRAIN_ROWS)
    test_npz = _write_npz(tmp_path / "test.npz", _TEST_ROWS)
    model_a, model_b = tmp_path / "m_a.joblib", tmp_path / "m_b.joblib"
    csv_a, csv_b = tmp_path / "p_a.csv", tmp_path / "p_b.csv"

    stage14.main(["fit", str(train_npz), str(model_a), "--seed", "7"])
    stage14.main(["predict", str(model_a), str(test_npz), str(csv_a)])
    stage14.main(["fit", str(train_npz), str(model_b), "--seed", "7"])
    stage14.main(["predict", str(model_b), str(test_npz), str(csv_b)])

    assert csv_a.read_text(encoding="utf-8") == csv_b.read_text(encoding="utf-8")
    cols, rows = _read_csv_rows(csv_a)
    assert cols == list(stage14.CSV_COLS)
    assert len(rows) == len(_TEST_ROWS)
    for row, (_, _, _, acc, _) in zip(rows, _TEST_ROWS):
        assert float(row["human_accuracy"]) == pytest.approx(acc)
        poly_cont = float(row["gop_poly_continuous"])
        svr_cont = float(row["gop_svr_continuous"])
        assert np.isfinite(poly_cont) and np.isfinite(svr_cont)
        assert int(row["gop_poly"]) == int(stage14.round_score(poly_cont, floor=1))
        assert int(row["gop_svr"]) == int(stage14.round_score(svr_cont, floor=1))
        assert int(row["gop_poly"]) in (0, 1, 2)
        assert int(row["gop_svr"]) in (0, 1, 2)


def test_shared_rng_reproduces_unmodified_upstream_sampling(tmp_path: Path) -> None:
    seed = 7
    train_npz = _write_npz(tmp_path / "train.npz", _TRAIN_ROWS)
    saved_state = np.random.get_state()

    bundle = stage14.fit(str(train_npz), str(tmp_path / "model.joblib"), seed=seed)

    data = stage14.load_dataset(str(train_npz))
    labels = np.asarray(
        [int(stage14.round_score(s, floor=1)) for s in data["human_accuracy"]],
        dtype=np.int64,
    )
    gops, phones_col = data["gop"], data["phone"]
    sorted_phones = sorted(set(phones_col.tolist()))

    # Unmodified Kaldi upstream pattern: np.random.seed(seed) + RandomOverSampler().
    try:
        np.random.seed(seed)
        upstream_samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        upstream_poly: dict[str, tuple[np.ndarray, float]] = {}
        for ph in sorted_phones:
            rows = np.flatnonzero(phones_col == ph)
            g_up, y_up = RandomOverSampler().fit_resample(gops[rows].reshape(-1, 1), labels[rows])
            x_up = PolynomialFeatures(degree=2).fit_transform(g_up)
            upstream_samples[ph] = (x_up, y_up)
            reg = LinearRegression().fit(x_up, y_up.astype(np.float64))
            upstream_poly[ph] = (
                np.asarray(reg.coef_, dtype=np.float64).ravel(),
                float(reg.intercept_),
            )
    finally:
        np.random.set_state(saved_state)

    shared_rng = np.random.RandomState(seed)
    rng_positions = [shared_rng.get_state()[2]]
    for ph in sorted_phones:
        rows = np.flatnonzero(phones_col == ph)
        x_poly = PolynomialFeatures(degree=2).fit_transform(gops[rows].reshape(-1, 1))
        x_ours, y_ours = stage14.balanced_sampling(x_poly, labels[rows], shared_rng)
        x_up, y_up = upstream_samples[ph]
        assert np.array_equal(x_ours, x_up)
        assert np.array_equal(y_ours, y_up)
        rng_positions.append(shared_rng.get_state()[2])

        coef_ours, intercept_ours = bundle["poly_models"][ph]
        coef_up, intercept_up = upstream_poly[ph]
        np.testing.assert_allclose(coef_ours, coef_up, rtol=0.0, atol=1e-12)
        assert intercept_ours == pytest.approx(intercept_up, rel=0.0, abs=1e-12)

    assert len(set(rng_positions)) == len(sorted_phones) + 1


def test_rejects_speaker_and_utterance_leakage(tmp_path: Path) -> None:
    train_npz = _write_npz(tmp_path / "train.npz", _TRAIN_ROWS)
    model = tmp_path / "model.joblib"
    stage14.fit(str(train_npz), str(model), seed=0)

    leaked_speaker_rows = [
        ("te_leak_u0", "spk_tr1", "AA", 1.0, -2.5),
        ("te_leak_u0", "spk_te1", "B", 2.0, -0.5),
    ]
    leaked_speaker_npz = _write_npz(tmp_path / "leaked_speaker.npz", leaked_speaker_rows)
    with pytest.raises(ValueError, match="speaker overlap"):
        stage14.predict(str(model), str(leaked_speaker_npz), str(tmp_path / "out_spk.csv"))

    leaked_utt_rows = [
        ("tr_u0", "spk_te2", "AA", 1.0, -2.5),
        ("te_clean_u1", "spk_te2", "B", 2.0, -0.5),
    ]
    leaked_utt_npz = _write_npz(tmp_path / "leaked_utt.npz", leaked_utt_rows)
    with pytest.raises(ValueError, match="utterance overlap"):
        stage14.predict(str(model), str(leaked_utt_npz), str(tmp_path / "out_utt.csv"))


def test_split_agnostic_unlabeled_predict_and_label_validation(tmp_path: Path) -> None:
    train_npz = _write_npz(tmp_path / "train.npz", _TRAIN_ROWS)
    model = tmp_path / "model.joblib"
    stage14.fit(str(train_npz), str(model), seed=0)

    # fit still requires human_accuracy.
    train_unlabeled = _write_npz(
        tmp_path / "train_unlabeled.npz", _TRAIN_ROWS, include_labels=False
    )
    with pytest.raises(ValueError, match="human_accuracy"):
        stage14.fit(str(train_unlabeled), str(tmp_path / "unused.joblib"), seed=0)

    # predict works with labeled, perturbed-label, and unlabeled (minimal optional arrays) NPZ
    # and never uses gold labels in feature math.
    test_labeled = _write_npz(tmp_path / "test_labeled.npz", _TEST_ROWS, include_labels=True)
    perturbed_rows = [(u, s, p, 2.0 - acc, g) for u, s, p, acc, g in _TEST_ROWS]
    test_perturbed = _write_npz(
        tmp_path / "test_perturbed.npz", perturbed_rows, include_labels=True
    )
    test_unlabeled = _write_npz(
        tmp_path / "test_unlabeled.npz",
        _TEST_ROWS,
        include_labels=False,
        include_optional=False,
    )

    csv_labeled = tmp_path / "labeled.csv"
    csv_perturbed = tmp_path / "perturbed.csv"
    csv_unlabeled = tmp_path / "unlabeled.csv"
    stage14.predict(str(model), str(test_labeled), str(csv_labeled))
    stage14.predict(str(model), str(test_perturbed), str(csv_perturbed))
    stage14.predict(str(model), str(test_unlabeled), str(csv_unlabeled))

    cols_l, rows_l = _read_csv_rows(csv_labeled)
    cols_p, rows_p = _read_csv_rows(csv_perturbed)
    cols_u, rows_u = _read_csv_rows(csv_unlabeled)
    assert cols_l == cols_p == cols_u == list(stage14.CSV_COLS)

    pred_cols = (
        "key",
        "utterance",
        "speaker",
        "phone",
        "gop",
        "gop_poly",
        "gop_svr",
        "gop_poly_continuous",
        "gop_svr_continuous",
    )
    for rl, rp, ru in zip(rows_l, rows_p, rows_u):
        assert ru["human_accuracy"] == ""
        for col in pred_cols:
            assert rl[col] == rp[col] == ru[col]

    # When human_accuracy is supplied to predict, shape and finiteness are validated.
    bad_shape_npz = _write_npz(
        tmp_path / "test_bad_shape.npz",
        _TEST_ROWS,
        include_labels=True,
        label_override=np.zeros((len(_TEST_ROWS), 1), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="human_accuracy"):
        stage14.predict(str(model), str(bad_shape_npz), str(tmp_path / "bad_shape.csv"))

    bad_len_npz = _write_npz(
        tmp_path / "test_bad_len.npz",
        _TEST_ROWS,
        include_labels=True,
        label_override=np.zeros(len(_TEST_ROWS) - 1, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="human_accuracy"):
        stage14.predict(str(model), str(bad_len_npz), str(tmp_path / "bad_len.csv"))

    nan_label_npz = _write_npz(
        tmp_path / "test_nan_label.npz",
        _TEST_ROWS,
        include_labels=True,
        label_override=np.asarray([0.0, np.nan, 1.0, 2.0, 0.5, 1.5], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="non-finite"):
        stage14.predict(str(model), str(nan_label_npz), str(tmp_path / "nan_label.csv"))
