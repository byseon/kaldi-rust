from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "egs" / "gop_speechocean762"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import korean_compare


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


@pytest.mark.parametrize("aa_supported", [True, False])
def test_prepare_filters_density_pairs_and_retains_hmm(tmp_path, aa_supported):
    pytest.importorskip("sklearn")
    grp = tmp_path / "cohort"
    grp.mkdir()
    out = tmp_path / "out"
    for split, phones in [("train", ["AA", "AA", "IY", "IY"]), ("test", ["IY", "AA", "IY", "AA"])]:
        keys = [f"{split}-{i}" for i in range(4)]
        cols = dict(
            key=keys,
            utterance=keys,
            speaker=keys,
            phone=phones,
            wav=["a.wav"] * 4,
            start=np.arange(4),
            end=np.arange(4) + 1,
        )
        if split == "train":
            cols["utterance_total"] = [10, 10 if aa_supported else 0, 10, 0]
        np.savez(grp / f"{split}.npz", **cols)
    _write_csv(
        grp / "probe.csv",
        ["key", "pair", "case", "margin", "target_delta"],
        [
            dict(key=f"test-{i}", pair=phone, case=int(i < 2), margin=i, target_delta=i)
            for i, phone in enumerate(["IY", "AA", "IY", "AA"])
        ],
    )
    cov = korean_compare.prepare(out, [grp])
    assert cov["original_pairs"] == 2 and cov["eligible_pairs"] == int(aa_supported)
    expected = ["test-1", "test-3"] if aa_supported else []
    with np.load(out / "test.npz") as archive:
        assert archive["key"].tolist() == expected
        assert archive["start"].tolist() == ([1, 3] if aa_supported else [])
    with (out / "labels.csv").open() as f:
        labels = list(csv.DictReader(f))
    assert len(labels) == 4
    assert {r["key"] for r in labels if r["eligible"] == "1"} == set(expected)
    scores = out / "scores.csv"
    _write_csv(scores, ["key", "mixgop"], [dict(key=k, mixgop=i) for i, k in enumerate(expected)])
    report = korean_compare.report(out, scores)
    assert report["eligible"]["pairs"] == int(aa_supported)
    assert report["eligible"]["metrics"]["-mixgop"]["auroc"] == (1.0 if aa_supported else None)
    assert report["all"]["metrics"]["-margin"]["control_wins"] == 2
