#!/usr/bin/env python3
# Adapted from Kaldi egs/gop_speechocean762/s5/local/:
# utils.py, gop_to_score_train.py, gop_to_score_eval.py,
# feat_to_score_train.py, feat_to_score_eval.py
# Copyright 2021  Xiaomi Corporation (Author: Junbo Zhang, Yongqing Wang)
# Licensed under the Apache License, Version 2.0 (the "License").
"""Stage 14 per-phone GOP quadratic regression and SVR pronunciation scoring.

Requires: numpy, scikit-learn, imbalanced-learn (imblearn), and joblib.
Security: MODEL_JOBLIB uses pickle-based joblib; load local trusted files only.
"""

import argparse
import csv
import os
import random

import joblib
import numpy as np
from imblearn.over_sampling import RandomOverSampler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR

REQ_STR, REQ_NUM = ("key", "utterance", "speaker", "phone"), ("human_accuracy", "gop")
OPT_STR, OPT_NUM = ("wav",), ("start", "end", "utterance_total")
CSV_COLS = (*REQ_STR, *REQ_NUM, "gop_poly", "gop_svr", "gop_poly_continuous", "gop_svr_continuous")


def round_score(
    score: float, floor: float = 0.1, min_val: float = 0.0, max_val: float = 2.0
) -> float:
    return round(max(min(max_val, float(score)), min_val) / floor) * floor


def load_dataset(npz_path: str, require_labels: bool = True) -> dict[str, np.ndarray]:
    """Load and validate a shared-contract train/test .npz archive."""
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"Dataset not found: {npz_path}")
    req_num = REQ_NUM if require_labels else ("gop",)
    opt_num = OPT_NUM if require_labels else ("human_accuracy", *OPT_NUM)
    with np.load(npz_path, allow_pickle=False) as raw:
        missing = [k for k in (*REQ_STR, *req_num, "features") if k not in raw.files]
        if missing:
            raise ValueError(f"Missing required arrays in {npz_path}: {missing}")
        data = {k: raw[k] for k in raw.files}
    if data["key"].ndim != 1 or data["key"].size == 0:
        raise ValueError(f"'key' must be a non-empty 1D unicode array in {npz_path}")
    n = int(data["key"].size)
    for col in (*REQ_STR, *(c for c in OPT_STR if c in data)):
        arr = data[col]
        if arr.ndim != 1 or arr.shape[0] != n or arr.dtype.kind != "U":
            raise ValueError(f"'{col}' must be 1D numpy unicode of length {n}")
        if col in REQ_STR and any(not s.strip() for s in arr.tolist()):
            raise ValueError(f"'{col}' contains empty values")
    if len(set(data["key"].tolist())) != n:
        raise ValueError(f"Duplicate keys in {npz_path}")
    for col in (*req_num, *(c for c in opt_num if c in data), "features"):
        arr = data[col]
        ok = (
            (arr.ndim == 2 and arr.shape[0] == n and arr.shape[1] > 0)
            if col == "features"
            else (arr.ndim == 1 and arr.shape[0] == n)
        )
        if not ok or arr.dtype.kind not in ("i", "u", "f"):
            raise ValueError(f"Invalid shape/dtype for '{col}': {arr.shape}, {arr.dtype}")
        data[col] = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(data[col])):
            raise ValueError(f"'{col}' contains non-finite values")
    return data


def balanced_sampling(
    x: np.ndarray, y: np.ndarray, rng: np.random.RandomState
) -> tuple[np.ndarray, np.ndarray]:
    if len(np.unique(y)) < 2:
        return x, y
    return RandomOverSampler(random_state=rng).fit_resample(x, y)


def add_more_negative_data(
    phone_rows: dict[str, np.ndarray], labels: np.ndarray, py_rng: random.Random
):
    """Add score-2 examples from other phones as label-0 negatives per upstream utils."""
    phones = sorted(phone_rows)
    pos_by_ph = {ph: [int(i) for i in phone_rows[ph] if labels[i] == 2] for ph in phones}
    out, notes = {}, {}
    for cur_ph in phones:
        rows, y_cur = phone_rows[cur_ph], labels[phone_rows[cur_ph]]
        needed = 2 * int(np.sum(y_cur == 2)) - len(y_cur)
        if needed > 0:
            pool = [i for ph in phones if ph != cur_ph for i in pos_by_ph[ph]]
            k = min(needed, len(pool))
            if k < needed:
                notes[cur_ph] = "no_negative_pool" if k == 0 else f"capped_negatives:{k}/{needed}"
            if k > 0:
                rows = np.concatenate([rows, np.asarray(py_rng.sample(pool, k), dtype=np.int64)])
                y_cur = np.concatenate([y_cur, np.zeros(k, dtype=np.int64)])
        out[cur_ph] = (rows, y_cur)
    return out, notes


def fit(train_npz: str, model_joblib: str, seed: int = 0) -> dict:
    """Fit per-phone quadratic poly and SVR models and save local MODEL_JOBLIB."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"--seed must be a non-negative integer, got {seed!r}")
    py_rng, rng = random.Random(seed), np.random.RandomState(seed)
    data = load_dataset(train_npz, require_labels=True)
    labels = np.asarray(
        [int(round_score(s, floor=1)) for s in data["human_accuracy"]], dtype=np.int64
    )
    gops, feats, phones_col = data["gop"], data["features"], data["phone"]
    phones = sorted(set(phones_col.tolist()))
    phone_rows = {ph: np.flatnonzero(phones_col == ph) for ph in phones}
    svr_sets, neg_notes = add_more_negative_data(phone_rows, labels, py_rng)
    poly_models, svr_models, rare_notes = {}, {}, {}
    for ph in phones:
        rows, y_ph = phone_rows[ph], labels[phone_rows[ph]]
        if len(np.unique(y_ph)) < 2:
            poly_models[ph] = (np.zeros(3, dtype=np.float64), float(y_ph[0]))
            rare_notes.setdefault(ph, {})["poly"] = "single_class_constant"
        else:
            x_poly = PolynomialFeatures(degree=2).fit_transform(gops[rows].reshape(-1, 1))
            x_res, y_res = balanced_sampling(x_poly, y_ph, rng)
            reg = LinearRegression().fit(x_res, y_res.astype(np.float64))
            coef, b = np.asarray(reg.coef_, dtype=np.float64).ravel(), float(reg.intercept_)
            if not (np.all(np.isfinite(coef)) and np.isfinite(b)):
                raise ValueError(f"Non-finite polynomial fit for phone {ph}")
            poly_models[ph] = (coef, b)
        if ph in neg_notes:
            rare_notes.setdefault(ph, {})["svr_negatives"] = neg_notes[ph]
        s_rows, y_s = svr_sets[ph]
        x_s, y_sf = feats[s_rows], y_s.astype(np.float64)
        if len(np.unique(y_s)) < 2:
            svr_models[ph] = DummyRegressor(strategy="constant", constant=float(y_s[0])).fit(
                x_s, y_sf
            )
            rare_notes.setdefault(ph, {})["svr"] = "single_class_constant"
        else:
            svr_models[ph] = SVR().fit(x_s, y_sf)
    bundle = {
        "schema_version": 1,
        "seed": seed,
        "feature_dim": int(feats.shape[1]),
        "phones": phones,
        "train_speakers": sorted(set(data["speaker"].tolist())),
        "train_utterances": sorted(set(data["utterance"].tolist())),
        "poly_models": poly_models,
        "svr_models": svr_models,
        "rare_class_notes": rare_notes,
    }
    os.makedirs(os.path.dirname(os.path.abspath(model_joblib)), exist_ok=True)
    joblib.dump(bundle, model_joblib)
    return bundle


def predict(model_joblib: str, test_npz: str, out_csv: str) -> None:
    """Load local trusted MODEL_JOBLIB (pickle-based), verify test split, write CSV."""
    if not os.path.isfile(model_joblib):
        raise FileNotFoundError(f"Model not found: {model_joblib}")
    bundle = joblib.load(model_joblib)  # Local trusted files only.
    req = {"feature_dim", "train_speakers", "train_utterances", "poly_models", "svr_models"}
    if (
        not isinstance(bundle, dict)
        or not req <= bundle.keys()
        or not isinstance(bundle["poly_models"], dict)
        or not isinstance(bundle["svr_models"], dict)
        or set(bundle["poly_models"]) != set(bundle["svr_models"])
        or not bundle["poly_models"]
        or type(bundle["feature_dim"]) is not int
        or bundle["feature_dim"] <= 0
        or not bundle["train_speakers"]
        or not bundle["train_utterances"]
    ):
        raise ValueError(f"Invalid model bundle: {model_joblib}")
    data = load_dataset(test_npz, require_labels=False)
    for col, bkey in (("speaker", "train_speakers"), ("utterance", "train_utterances")):
        overlap = set(bundle[bkey]) & set(data[col].tolist())
        if overlap:
            raise ValueError(f"Train/test {col} overlap ({len(overlap)}): {sorted(overlap)[:5]}")
    feats, gops, phones_col = data["features"], data["gop"], data["phone"]
    if feats.shape[1] != bundle["feature_dim"]:
        raise ValueError(
            f"Feature dim mismatch: expected {bundle['feature_dim']}, got {feats.shape[1]}"
        )
    test_phones = sorted(set(phones_col.tolist()))
    missing = sorted(set(test_phones) - set(bundle["poly_models"]))
    if missing:
        raise ValueError(f"Missing trained models for required test phones: {missing}")
    n = len(data["key"])
    poly_cont, svr_cont = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
    for ph in test_phones:
        idx = np.flatnonzero(phones_col == ph)
        c, b = bundle["poly_models"][ph]
        poly_cont[idx] = b + c[0] + c[1] * gops[idx] + c[2] * gops[idx] * gops[idx]
        svr_cont[idx] = np.asarray(
            bundle["svr_models"][ph].predict(feats[idx]), dtype=np.float64
        ).ravel()
    if not (np.all(np.isfinite(poly_cont)) and np.all(np.isfinite(svr_cont))):
        raise ValueError("Non-finite predictions generated")
    human_acc = data.get("human_accuracy")
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_COLS)
        w.writerows(
            (
                data["key"][i],
                data["utterance"][i],
                data["speaker"][i],
                phones_col[i],
                "" if human_acc is None else float(human_acc[i]),
                float(gops[i]),
                int(round_score(poly_cont[i], 1)),
                int(round_score(svr_cont[i], 1)),
                float(poly_cont[i]),
                float(svr_cont[i]),
            )
            for i in range(n)
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stage 14 GOP scoring (local trusted MODEL_JOBLIB only)."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_fit = sub.add_parser("fit", help="Fit per-phone poly and SVR models.")
    p_fit.add_argument("train_npz")
    p_fit.add_argument("model_joblib")
    p_fit.add_argument("--seed", type=int, default=0, help="Non-negative RNG seed (default: 0).")
    p_pred = sub.add_parser("predict", help="Predict using a local trusted MODEL_JOBLIB.")
    for arg in ("model_joblib", "test_npz", "out_csv"):
        p_pred.add_argument(arg)
    args = parser.parse_args(argv)
    if args.command == "fit":
        fit(args.train_npz, args.model_joblib, seed=args.seed)
    else:
        predict(args.model_joblib, args.test_npz, args.out_csv)


if __name__ == "__main__":
    main()
