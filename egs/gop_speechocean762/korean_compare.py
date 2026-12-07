#!/usr/bin/env python3
"""Multi-cohort Korean probe preparation and paired evaluation utility."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np

from mix_reference import reference_mask

STR_COLS = ("key", "utterance", "speaker", "phone", "wav")
TEST_COLS = (*STR_COLS, "start", "end")
TRAIN_COLS = (*TEST_COLS, "utterance_total")
LABEL_COLS = ("key", "pair", "case", "margin", "target_delta", "eligible")


def _fnum(raw: str | None, name: str) -> float:
    x = float("" if raw is None else raw)
    if not math.isfinite(x):
        raise ValueError(f"non-finite {name}")
    return x


def _bit(raw: str | None, name: str) -> int:
    s = "" if raw is None else raw.strip()
    if s not in ("0", "1"):
        raise ValueError(f"invalid {name}: {raw!r}")
    return int(s)


def _uniq(keys: list[str], tag: str) -> set[str]:
    seen = set(keys)
    if len(seen) != len(keys) or "" in seen:
        raise ValueError(f"duplicate or empty keys in {tag}")
    return seen


def _load_concat(paths: list[Path], req: tuple[str, ...]) -> dict[str, np.ndarray]:
    parts = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            if not set(req).issubset(z.files):
                raise ValueError(f"{p}: missing required columns")
            d = {k: z[k] for k in z.files}
        n = d["key"].shape[0] if d["key"].ndim == 1 else -1
        for k, a in d.items():
            if n < 0 or a.ndim < 1 or a.shape[0] != n or (k in req and a.ndim != 1):
                raise ValueError(f"{p}: invalid shape for {k}")
            if k in STR_COLS and a.dtype.kind != "U":
                if a.size:
                    raise ValueError(f"{p}: {k} must be unicode")
                d[k] = np.empty(0, dtype="U1")
        parts.append(d)
    if not parts:
        return {k: np.empty(0, dtype="U1" if k in STR_COLS else np.float64) for k in req}
    return {
        k: np.concatenate([d[k] for d in parts], axis=0)
        for k in parts[0]
        if all(k in d for d in parts)
    }


def _read_rows(path: Path, prefix: str | None = None) -> list[dict]:
    req = set(LABEL_COLS) if prefix is None else {"key", "pair", "case", "margin", "target_delta"}
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if not req.issubset(r.fieldnames or ()):
            raise ValueError(f"{path}: missing required columns")
        rows = []
        for row in r:
            k, p = row.get("key") or "", row.get("pair") or ""
            if not k or not p:
                raise ValueError(f"{path}: empty key or pair")
            item = {
                "key": k,
                "pair": p if prefix is None else f"{prefix}:{p}",
                "case": _bit(row.get("case"), "case"),
                "margin": _fnum(row.get("margin"), "margin"),
                "target_delta": _fnum(row.get("target_delta"), "target_delta"),
            }
            if prefix is None:
                item["eligible"] = _bit(row.get("eligible"), "eligible")
            rows.append(item)
    return rows


def _group_pairs(rows: list[dict]) -> dict[str, tuple[dict, dict]]:
    grp: dict[str, list[dict]] = {}
    for row in rows:
        grp.setdefault(row["pair"], []).append(row)
    out = {}
    for pid, items in grp.items():
        if len(items) != 2 or {r["case"] for r in items} != {0, 1}:
            raise ValueError(f"pair {pid} must have exact cases {{0, 1}}")
        out[pid] = (items[0], items[1]) if items[0]["case"] == 0 else (items[1], items[0])
    return out


def prepare(outdir: Path, groupdirs: list[Path]) -> dict:
    test = _load_concat([g / "test.npz" for g in groupdirs], TEST_COLS)
    train = _load_concat(
        [g / "train.npz" for g in groupdirs if (g / "train.npz").exists()], TRAIN_COLS
    )
    rows = [r for i, g in enumerate(groupdirs) for r in _read_rows(g / "probe.csv", str(i))]
    test_keys = _uniq(test["key"].tolist(), "test")
    _uniq(train["key"].tolist(), "train")
    if _uniq([r["key"] for r in rows], "probe") != test_keys:
        raise ValueError("probe and test keys must match one-to-one")

    t_utts, t_spks = set(test["utterance"].tolist()), set(test["speaker"].tolist())
    keep = np.fromiter(
        (
            u not in t_utts and s not in t_spks
            for u, s in zip(train["utterance"].tolist(), train["speaker"].tolist())
        ),
        dtype=bool,
        count=len(train["key"]),
    )
    filtered = len(train["key"]) - int(keep.sum())
    train = {k: v[keep] for k, v in train.items()}
    if set(train["key"].tolist()) & test_keys:
        raise ValueError("duplicate token keys across train and test")

    meta = dict(zip(test["key"].tolist(), zip(test["phone"].tolist(), test["speaker"].tolist())))
    p_counts = Counter(train["phone"].tolist())
    ref_counts = Counter(train["phone"][reference_mask(train)].tolist())
    pairs = _group_pairs(rows)
    elig_pairs = 0
    elig_keys: set[str] = set()
    for pid, (c, x) in pairs.items():
        (p0, s0), (p1, s1) = meta[c["key"]], meta[x["key"]]
        if p0 != p1 or s0 == s1:
            raise ValueError(f"pair {pid} must share phone with different speakers")
        elig = int(ref_counts[p0] >= 2)
        elig_pairs += elig
        c["eligible"] = x["eligible"] = elig
        if elig:
            elig_keys.update((c["key"], x["key"]))

    keep_test = np.fromiter(
        (k in elig_keys for k in test["key"].tolist()),
        dtype=bool,
        count=len(test["key"]),
    )
    elig_test = {k: v[keep_test] for k, v in test.items()}

    outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir / "train.npz", **train)
    np.savez(outdir / "test.npz", **elig_test)
    with (outdir / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLS)
        w.writeheader()
        w.writerows(rows)
    vocab = sorted(p_counts)
    cov = {
        "num_groups": len(groupdirs),
        "train_rows": len(train["key"]),
        "train_utterances": len(set(train["utterance"].tolist())),
        "train_speakers": len(set(train["speaker"].tolist())),
        "train_phone_count": len(vocab),
        "train_phone_vocabulary": vocab,
        "train_phone_counts": {p: p_counts[p] for p in vocab},
        "filtered_overlap_rows": filtered,
        "test_rows": len(test["key"]),
        "original_pairs": len(pairs),
        "eligible_pairs": elig_pairs,
        "excluded_pairs": len(pairs) - elig_pairs,
    }
    (outdir / "coverage.json").write_text(json.dumps(cov, indent=2) + "\n", encoding="utf-8")
    return cov


def _eval(pairs: list[tuple[dict, dict]], score_maps: dict[str, dict[str, float]]) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    n = len(pairs)
    y = np.array([0, 1] * n, dtype=int)
    metrics = {}
    for name, smap in score_maps.items():
        sc = [(-smap[c["key"]], -smap[x["key"]]) for c, x in pairs]
        wins = sum(sx > s0 for s0, sx in sc)
        ties = sum(sx == s0 for s0, sx in sc)
        flat = [v for pair in sc for v in pair]
        metrics[name] = {
            "control_wins": wins,
            "ties": ties,
            "case_wins": n - wins - ties,
            "tie_half_paired_win": (wins + 0.5 * ties) / n if n else None,
            "auroc": float(roc_auc_score(y, flat)) if n else None,
            "ap": float(average_precision_score(y, flat)) if n else None,
        }
    return {"pairs": n, "cases": n, "controls": n, "metrics": metrics}


def report(outdir: Path, scores_csv: Path) -> dict:
    rows = _read_rows(outdir / "labels.csv")
    _uniq([r["key"] for r in rows], "labels")
    all_pairs = list(_group_pairs(rows).values())
    if any(c["eligible"] != x["eligible"] for c, x in all_pairs):
        raise ValueError("inconsistent pair eligibility in labels.csv")
    elig_pairs = [p for p in all_pairs if p[0]["eligible"] == 1]
    elig_keys = {r["key"] for p in elig_pairs for r in p}

    mixgop: dict[str, float] = {}
    with scores_csv.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        fields = list(r.fieldnames or ())
        if len(fields) != len(set(fields)) or not {"key", "mixgop"} <= set(fields):
            raise ValueError("scores CSV requires unique key and mixgop columns")
        for row in r:
            k = row.get("key") or ""
            if not k or k in mixgop:
                raise ValueError("missing or duplicate key in scores CSV")
            mixgop[k] = _fnum(row.get("mixgop"), "mixgop")
    if set(mixgop) != elig_keys:
        raise ValueError("scores CSV keys must match exact eligible keys")

    margins = {r["key"]: r["margin"] for r in rows}
    tdeltas = {r["key"]: r["target_delta"] for r in rows}
    out = {
        "eligible": _eval(
            elig_pairs, {"-mixgop": mixgop, "-margin": margins, "-target_delta": tdeltas}
        ),
        "all": _eval(all_pairs, {"-margin": margins}),
    }
    (outdir / "report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Multi-cohort Korean probe preparation and evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("outdir", type=Path)
    p1.add_argument("groupdirs", nargs="+", type=Path)
    p2 = sub.add_parser("report")
    p2.add_argument("outdir", type=Path)
    p2.add_argument("scores_csv", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.outdir, args.groupdirs)
    else:
        report(args.outdir, args.scores_csv)


if __name__ == "__main__":
    main()
