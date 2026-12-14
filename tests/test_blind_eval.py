import json
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("sklearn")

SCRIPT = (
    Path(__file__).resolve().parents[1] / "egs" / "gop_speechocean762" / "blind_eval.py"
)
sys.path.insert(0, str(SCRIPT.parent))
import blind_eval


def _w(path: Path, rows: list[dict | str]) -> Path:
    path.write_text(
        "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


def _gold(
    uid: str,
    spk: str,
    words: list[tuple[str, list[tuple[str, bool | None]]]],
    lang: str = "en",
) -> dict:
    return {
        "utterance_id": uid,
        "speaker": spk,
        "language": lang,
        "words": [
            {"word": w, "phones": [{"phone": p, "error": e} for p, e in ps]}
            for w, ps in words
        ],
    }


def _score(uid: str, words: list[tuple[str, list[tuple[str, float]]]]) -> dict:
    return {
        "utterance_id": uid,
        "words": [
            {"word": w, "phones": [{"phone": p, "error_score": s} for p, s in ps]}
            for w, ps in words
        ],
    }


def test_ties_frozen_threshold_no_leakage_and_cli(tmp_path: Path) -> None:
    dg = _w(
        tmp_path / "dg.jsonl",
        [
            _gold(
                "d1",
                "sd1",
                [("cat", [("K", False), ("AE1", False), ("T", True), ("S", True)])],
            )
        ],
    )
    ds = _w(
        tmp_path / "ds.jsonl",
        [_score("d1", [("CAT", [("K", 0.5), ("AE", 0.5), ("T", 0.5), ("S", 0.9)])])],
    )
    tg1 = _w(
        tmp_path / "tg1.jsonl",
        [_gold("t1", "st1", [("go", [("G", False), ("OW1", True)])])],
    )
    ts1 = _w(
        tmp_path / "ts1.jsonl", [_score("t1", [("go", [("G", 0.1), ("OW", 0.3)])])]
    )
    out1, out2 = tmp_path / "out1.json", tmp_path / "out2.json"
    subprocess.run(
        [sys.executable, str(SCRIPT), str(ds), str(dg), str(ts1), str(tg1), str(out1)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(SCRIPT), str(ds), str(dg), str(ts1), str(tg1), str(out2)],
        check=True,
    )
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    r1 = json.loads(out1.read_text(encoding="utf-8"))
    dm, tm = r1["dev"]["metrics"], r1["test"]["metrics"]
    assert r1["threshold"]["value"] == 0.9 and dm["f1"] == pytest.approx(2 / 3)
    assert (dm["tp"], dm["fp"], dm["tn"], dm["fn"], dm["fpr"]) == (1, 0, 2, 1, 0.0)
    assert (tm["tp"], tm["fp"], tm["f1"], tm["auroc"], tm["average_precision"]) == (
        0,
        0,
        0.0,
        1.0,
        1.0,
    )
    tg2 = _w(
        tmp_path / "tg2.jsonl",
        [_gold("t1", "st1", [("go", [("G", True), ("OW1", False)])])],
    )
    ts2 = _w(
        tmp_path / "ts2.jsonl", [_score("t1", [("go", [("G", 0.99), ("OW", -5.0)])])]
    )
    r2 = blind_eval.evaluate(ds, dg, ts2, tg2, tmp_path / "out3.json")
    assert (
        r2["threshold"]["value"] == 0.9
        and r2["dev"] == r1["dev"]
        and (r2["test"]["metrics"]["tp"], r2["test"]["metrics"]["tn"]) == (1, 1)
    )


def test_coverage_failures_empty_gold_and_mismatches(tmp_path: Path) -> None:
    dg = _w(
        tmp_path / "dg.jsonl",
        [
            _gold(
                "d1",
                "sd1",
                [
                    ("oov", []),
                    ("Cat", [("K", False), ("AE1", None), ("T", True), ("S", False)]),
                    ("Dog", [("D", False), ("AO1", True), ("G", False)]),
                ],
            ),
            _gold("d2", "sd2", [("hi", [("HH", False), ("AY1", True)])]),
            _gold("d3", "sd2", [("no", [("N", False)])]),
            _gold("d4", "sd2", [("ok", [("OW1", True)])]),
        ],
    )
    ds = _w(
        tmp_path / "ds.jsonl",
        [
            _score(
                "d1",
                [
                    ("oov", []),
                    ("cat", [("K", 0.1), ("AE", 0.5), ("T", 0.8), ("S", None)]),
                    ("dog", [("D", 0.1), ("G", 0.9)]),
                ],
            ),
            {
                "utterance_id": "d2",
                "status": "error",
                "error": "align failed",
                "words": [],
            },
            {"utterance_id": "d4", "error": "legacy error"},
        ],
    )
    tg = _w(
        tmp_path / "tg.jsonl",
        [
            _gold(
                "t1",
                "st1",
                [
                    ("한글", [("a1", True), ("b", False)]),
                    ("말", [("m", False), ("a1", True)]),
                ],
                lang="ko",
            ),
            _gold(
                "t2",
                "st1",
                [("one", [("W", False)]), ("two", [("T", True)])],
                lang="en",
            ),
        ],
    )
    ts = _w(
        tmp_path / "ts.jsonl",
        [
            _score(
                "t1",
                [("한글", [("a", 0.9), ("b", 0.1)]), ("말", [("m", 0.1), ("a1", 0.9)])],
            ),
            _score("t2", [("two", [("T", 0.9)]), ("one", [("W", 0.1)])]),
        ],
    )
    rep = blind_eval.evaluate(ds, dg, ts, tg, tmp_path / "out.json")
    dc, tc = rep["dev"]["coverage"], rep["test"]["coverage"]
    assert (
        dc["utterances"],
        dc["speakers"],
        dc["score_rows"],
        dc["scored_utterances"],
        dc["failed_utterances"],
        dc["missing_utterances"],
    ) == (4, 2, 3, 1, 2, 1)
    assert (
        dc["unannotated_phones"],
        dc["eligible_phones"],
        dc["scored_phones"],
        dc["failed_phones"],
        dc["missing_phones"],
        dc["mismatched_phones"],
    ) == (1, 10, 2, 3, 1, 3)
    assert dc["null_score_phones"] == 1
    assert dc["positive_rate"] == pytest.approx(1 / 4) and dc[
        "negative_rate"
    ] == pytest.approx(1 / 6)
    assert (tc["eligible_phones"], tc["scored_phones"], tc["mismatched_phones"]) == (
        6,
        2,
        4,
    )


def test_integrity_and_validation_rejections(tmp_path: Path) -> None:
    dg0, ds0 = (
        [_gold("d1", "sd1", [("a", [("AA1", False), ("T", True)])])],
        [_score("d1", [("a", [("AA", 0.1), ("T", 0.9)])])],
    )
    tg0, ts0 = (
        [_gold("t1", "st1", [("b", [("B", False), ("IY1", True)])])],
        [_score("t1", [("b", [("B", 0.1), ("IY", 0.9)])])],
    )
    cases = [
        (ds0, dg0 + dg0, ts0, tg0),
        (ds0 + ds0, dg0, ts0, tg0),
        (ds0 + [_score("unknown", [])], dg0, ts0, tg0),
        (ds0, dg0, ts0, [_gold("d1", "st1", [("b", [("B", False), ("IY1", True)])])]),
        (ds0, dg0, ts0, [_gold("t1", "sd1", [("b", [("B", False), ("IY1", True)])])]),
        (
            [
                '{"utterance_id":"d1","words":[{"word":"a","phones":[{"phone":"AA","error_score":NaN},{"phone":"T","error_score":0.9}]}]}'
            ],
            dg0,
            ts0,
            tg0,
        ),
        ([_score("d1", [("a", [("AA", True), ("T", 0.9)])])], dg0, ts0, tg0),
        (
            [
                {
                    "utterance_id": "d1",
                    "status": "error",
                    "error": "x",
                    "words": [{"word": "a", "phones": []}],
                }
            ],
            dg0,
            ts0,
            tg0,
        ),
        (ds0, dg0, ts0, [_gold("t1", "st1", [("b", [("B", False), ("IY1", False)])])]),
    ]
    for i, (ds_r, dg_r, ts_r, tg_r) in enumerate(cases):
        with pytest.raises(ValueError):
            blind_eval.evaluate(
                _w(tmp_path / f"ds{i}", ds_r),
                _w(tmp_path / f"dg{i}", dg_r),
                _w(tmp_path / f"ts{i}", ts_r),
                _w(tmp_path / f"tg{i}", tg_r),
                tmp_path / f"o{i}.json",
            )
    dg = _w(tmp_path / "dg_ok", dg0)
    orig = dg.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        blind_eval.evaluate(
            _w(tmp_path / "ds_ok", ds0),
            dg,
            _w(tmp_path / "ts_ok", ts0),
            _w(tmp_path / "tg_ok", tg0),
            dg,
        )
    assert dg.read_text(encoding="utf-8") == orig


def test_conservative_operating_point(tmp_path: Path) -> None:
    ph = ["A", "B", "C", "D", "E", "F", "G"]
    dg = _w(
        tmp_path / "dg.jsonl",
        [_gold("d1", "sd1", [("ties", list(zip(ph, [False] * 5 + [True, True])))])],
    )
    ds = _w(
        tmp_path / "ds.jsonl",
        [_score("d1", [("ties", list(zip(ph, [0.9, 0.5, 0.5, 0.5, 0.1, 0.5, 0.95])))])],
    )
    tg = _w(
        tmp_path / "tg.jsonl",
        [_gold("t1", "st1", [("go", [("G", False), ("OW", True)])])],
    )
    ts1 = _w(tmp_path / "ts1.jsonl", [_score("t1", [("go", [("G", 0.99), ("OW", 0.1)])])])
    ts2 = _w(tmp_path / "ts2.jsonl", [_score("t1", [("go", [("G", -1.0), ("OW", 2.0)])])])

    r_tie = blind_eval.evaluate(ds, dg, ts1, tg, tmp_path / "tie.json", max_dev_fpr=0.4)
    cop = r_tie["conservative_operating_point"]
    assert r_tie["threshold"]["value"] == 0.95 and cop["threshold"] == {
        "value": 0.5,
        "selected_on": "dev_negatives",
        "criterion": "max_dev_fpr",
        "max_dev_fpr": 0.4,
        "max_dev_fp": 2,
        "dev_negative_count": 5,
        "comparator": ">",
        "decision_rule": "error_score > threshold",
        "test_fpr_policy": "measured_not_guaranteed",
    }
    dm, tm = cop["dev"], cop["test"]
    assert (dm["tp"], dm["fp"], dm["tn"], dm["fn"], dm["precision"], dm["recall"], dm["f1"], dm["fpr"]) == (
        1, 1, 4, 1, 0.5, 0.5, 0.5, 0.2
    )
    assert (tm["tp"], tm["fp"], tm["tn"], tm["fn"], tm["fpr"]) == (0, 1, 0, 1, 1.0)

    r_t2 = blind_eval.evaluate(ds, dg, ts2, tg, tmp_path / "t2.json", max_dev_fpr=0.4)
    assert (
        r_t2["conservative_operating_point"]["threshold"] == cop["threshold"]
        and r_t2["conservative_operating_point"]["dev"] == cop["dev"]
        and r_t2["conservative_operating_point"]["test"]["fpr"] == 0.0
    )
    ds_pos = _w(
        tmp_path / "ds_pos.jsonl",
        [_score("d1", [("ties", list(zip(ph, [0.9, 0.5, 0.5, 0.5, 0.1, 0.0, 0.2])))])],
    )
    r_pos = blind_eval.evaluate(ds_pos, dg, ts1, tg, tmp_path / "pos.json", max_dev_fpr=0.4)
    assert r_pos["conservative_operating_point"]["threshold"] == cop["threshold"]

    r_def = blind_eval.evaluate(ds, dg, ts1, tg, tmp_path / "def.json")
    assert (
        r_def["conservative_operating_point"]["threshold"]["value"],
        r_def["conservative_operating_point"]["threshold"]["max_dev_fp"],
        r_def["conservative_operating_point"]["dev"]["fpr"],
    ) == (0.9, 0, 0.0)

    out0 = tmp_path / "zero.json"
    subprocess.run(
        [sys.executable, str(SCRIPT), str(ds), str(dg), str(ts1), str(tg), str(out0), "--max-dev-fpr", "0"],
        check=True,
    )
    r0 = json.loads(out0.read_text(encoding="utf-8"))
    assert (
        r0["conservative_operating_point"]["threshold"]["max_dev_fpr"],
        r0["conservative_operating_point"]["threshold"]["value"],
        r0["conservative_operating_point"]["dev"]["fp"],
    ) == (0.0, 0.9, 0)

    ds_hi = _w(
        tmp_path / "ds_hi.jsonl",
        [_score("d1", [("ties", list(zip(ph, [sys.float_info.max, 0.5, 0.5, 0.5, 0.1, 0.5, 0.9])))])],
    )
    r_hi = blind_eval.evaluate(ds_hi, dg, ts1, tg, tmp_path / "hi.json", max_dev_fpr=0.0)
    dh = r_hi["conservative_operating_point"]["dev"]
    assert r_hi["conservative_operating_point"]["threshold"]["value"] == sys.float_info.max
    assert (dh["tp"], dh["fp"], dh["tn"], dh["fn"], dh["precision"], dh["recall"], dh["f1"], dh["fpr"]) == (
        0, 0, 5, 2, 0.0, 0.0, 0.0, 0.0
    )

    y100, s100 = [0] * 100 + [1], [float(i) for i in range(100)] + [100.0]
    thr, max_fp, n_neg = blind_eval.select_fpr_threshold(y100, s100, 0.29)
    assert (thr, max_fp, n_neg) == (70.0, 29, 100)
    assert blind_eval.compute_metrics(y100, s100, thr, strict=True)["fp"] == 29
    assert blind_eval.compute_metrics(y100, s100, thr)["fp"] == 30

    for bad in (-0.01, 1.0, 1.5, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            blind_eval.evaluate(ds, dg, ts1, tg, tmp_path / "bad.json", max_dev_fpr=bad)
    res = subprocess.run(
        [sys.executable, str(SCRIPT), str(ds), str(dg), str(ts1), str(tg), str(tmp_path / "bad_cli.json"), "--max-dev-fpr", "1.0"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0 and not (tmp_path / "bad.json").exists() and not (tmp_path / "bad_cli.json").exists()
