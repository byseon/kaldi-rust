"""Compare GOP, Stage14, MixGOP, and optional forward-shard predictions."""

import argparse, csv, json, math
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

META_COLS = ("utterance", "speaker", "phone")
STR_COLS = ("key", *META_COLS)
NUM_COLS = ("human_accuracy", "gop")
STAGE_PREDS = ("gop_poly", "gop_svr", "gop_poly_continuous", "gop_svr_continuous")
FWD_COL = "forward_log_score_delta_per_frame"


def parse_finite(raw, col, key):
    val = float(raw) if raw and raw.strip() else math.nan
    if not math.isfinite(val):
        raise ValueError(f"Invalid {col} for {key!r}")
    return val


def load_test_npz(path: Path):
    with np.load(path, allow_pickle=False) as data:
        if any(c not in data.files for c in STR_COLS + NUM_COLS):
            raise ValueError("test_npz missing required columns")
        raw = {c: data[c] for c in STR_COLS + NUM_COLS}
    if len({a.shape for a in raw.values()}) != 1 or raw["key"].ndim != 1 or not raw["key"].size:
        raise ValueError("test_npz requires non-empty equal-length 1D arrays")
    if any(raw[c].dtype.kind not in ("U", "S") for c in STR_COLS):
        raise ValueError("test_npz string columns must be unicode/bytes")
    ref = {c: raw[c].astype(str).tolist() for c in STR_COLS}
    ref |= {c: np.asarray(raw[c], dtype=float) for c in NUM_COLS}
    if any(not np.all(np.isfinite(ref[c])) for c in NUM_COLS):
        raise ValueError("test_npz numeric columns must be finite")
    key_idx = {k: i for i, k in enumerate(ref["key"])}
    if len(key_idx) != len(ref["key"]) or any(not k.strip() for k in ref["key"]):
        raise ValueError("test_npz keys must be non-empty and unique")
    return ref, key_idx


def load_csv_scores(paths, id_cols, specs, key_idx, label, ref=None):
    n, seen = len(key_idx), set()
    out = {c: np.empty(n, dtype=float) for c in specs}
    base = id_cols + (META_COLS if ref else ())
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            cols = reader.fieldnames
            if not cols or len(cols) != len(set(cols)) or not (set(base) <= set(cols)):
                raise ValueError(f"{label}: invalid header")
            cmap = {k: next((c for c in opts if c in cols), None) for k, opts in specs.items()}
            if None in cmap.values():
                raise ValueError(f"{label}: missing score column")
            for row in reader:
                if None in row or None in row.values() or any(not row[c].strip() for c in id_cols):
                    raise ValueError(f"{label}: malformed row")
                key = ":".join(row[c] for c in id_cols)
                if key in seen or key not in key_idx:
                    raise ValueError(f"{label}: duplicate or unknown key {key!r}")
                seen.add(key)
                idx = key_idx[key]
                if ref and any(row[c] != ref[c][idx] for c in META_COLS):
                    raise ValueError(f"{label}: metadata mismatch for {key!r}")
                for out_c, src_c in cmap.items():
                    out[out_c][idx] = parse_finite(row[src_c], src_c, key)
    if len(seen) != n:
        raise ValueError(f"{label}: missing {n - len(seen)} keys")
    return out


def compute_metrics(human, is_err, scores):
    def corr(fn):
        if human.size < 2 or np.all(human == human[0]) or np.all(scores == scores[0]):
            return None
        val = float(fn(human, scores)[0])
        return val if math.isfinite(val) else None

    both = np.any(is_err) and not np.all(is_err)
    auc, ap = (
        (float(roc_auc_score(is_err, -scores)), float(average_precision_score(is_err, -scores)))
        if both
        else (None, None)
    )
    return {
        "pearson": corr(pearsonr),
        "spearman": corr(spearmanr),
        "error_auc": auc,
        "error_ap": ap,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    for name in ("test_npz", "stage_csv", "mix_csv", "output_dir"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--forward-shards", type=Path)
    args = parser.parse_args(argv)
    ref, key_idx = load_test_npz(args.test_npz)
    stage = load_csv_scores(
        [args.stage_csv],
        ("key",),
        {c: (c,) for c in NUM_COLS + STAGE_PREDS},
        key_idx,
        "stage_csv",
        ref,
    )
    if any(not np.all(np.isclose(stage[c], ref[c])) for c in NUM_COLS):
        raise ValueError("stage_csv: human_accuracy or gop mismatch")
    methods = {"gop": ref["gop"], **{c: stage[c] for c in STAGE_PREDS}}
    methods["mixgop"] = load_csv_scores(
        [args.mix_csv], ("key",), {"mixgop": ("mixgop",)}, key_idx, "mix_csv"
    )["mixgop"]
    if args.forward_shards is not None:
        shards = (
            sorted(p for p in args.forward_shards.glob("*/ratings.csv") if p.is_file())
            if args.forward_shards.is_dir()
            else []
        )
        if not shards:
            raise ValueError("forward-shards: no */ratings.csv found")
        methods[FWD_COL] = load_csv_scores(
            shards,
            ("utterance_id", "word_index", "phone_index"),
            {FWD_COL: (FWD_COL, "candidate_forward_gop")},
            key_idx,
            "forward_shards",
        )[FWD_COL]
    human, is_err = ref["human_accuracy"], (ref["human_accuracy"] < 2.0).astype(np.int8)
    n, phones = len(ref["key"]), sorted(set(ref["phone"]))
    report = {
        "num_samples": n,
        "num_error_samples": int(np.sum(is_err)),
        "mean_human_accuracy": float(np.mean(human)),
        "error_positive_rate": float(np.mean(is_err)),
        "num_speakers": len(set(ref["speaker"])),
        "num_utterances": len(set(ref["utterance"])),
        "observed_inventory_size": len(phones),
        "observed_phones": phones,
        "methods": {m: compute_metrics(human, is_err, v) for m, v in methods.items()},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([*STR_COLS, "human_accuracy", *methods])
        cols = [human, *methods.values()]
        writer.writerows(
            [*(ref[c][i] for c in STR_COLS), *(float(c[i]) for c in cols)] for i in range(n)
        )
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
