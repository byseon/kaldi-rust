#!/usr/bin/env python3
# Apache-2.0 (see ../../LICENSE). Upstream MixGoP reference (Apache-2.0; Choi et al., NAACL 2025):
# https://github.com/juice500ml/acoustic-units-for-ood/blob/eec838ffe40e6fb4271b5463cedb5446df0964b4/main.py
"""Exact full-covariance CPU MixGoP runner: fit and score one phone at a time."""

import argparse, csv, gc, os, pathlib, tempfile, time


def _write_csv_atomic(out_path: pathlib.Path, keys, scores) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write("key,mixgop\n")
            csv.writer(f, lineterminator="\n").writerows(
                (k, repr(float(s))) for k, s in zip(keys.tolist(), scores.tolist())
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, out_path)
    except BaseException:
        pathlib.Path(tmp_name).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Exact full-covariance CPU MixGoP runner.")
    for a, kw in (
        ("train_npz", {}),
        ("train_emb_npz", {}),
        ("test_npz", {}),
        ("test_emb_npz", {}),
        ("out_csv", {}),
        ("--threads", {"type": int, "default": 2}),
        ("--components", {"type": int, "default": 32}),
        ("--samples", {"type": int, "default": 512}),
    ):
        p.add_argument(a, **kw)
    args = p.parse_args(argv)
    if args.threads < 1 or args.components < 1 or args.samples < 2:
        p.error("--threads >= 1, --components >= 1, and --samples >= 2 are required")
    os.environ.update(
        {
            v: str(args.threads)
            for v in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        }
    )
    import numpy as np
    from mixgop import _load_data, _align_embeddings, _fit_phone
    from mix_reference import reference_mask
    from threadpoolctl import threadpool_limits

    fields = ("key", "utterance", "speaker", "phone")
    train = _load_data(pathlib.Path(args.train_npz), (*fields, "utterance_total"))
    test = _load_data(pathlib.Path(args.test_npz), fields)
    for field in ("key", "utterance", "speaker"):
        if set(train[field]).intersection(test[field]):
            raise ValueError(f"Train/test {field} overlap")
    x, tr_meta = _align_embeddings(train, pathlib.Path(args.train_emb_npz))
    x_test, te_meta = _align_embeddings(test, pathlib.Path(args.test_emb_npz))
    if tr_meta != te_meta or x.shape[1] != x_test.shape[1]:
        raise ValueError("Incompatible train/test embedding metadata or feature dimensions")
    ref_mask = reference_mask(train)
    ref_p, ref_k, x_ref = train["phone"][ref_mask], train["key"][ref_mask], x[ref_mask]
    te_p, te_k = test["phone"], test["key"]
    vocab = sorted(set(train["phone"]))
    for phone in set(te_p):
        if np.count_nonzero(ref_p == phone) < 2:
            raise ValueError(f"Need at least two training references for {phone}")
    args.n_components, args.max_samples = args.components, args.samples
    args.covariance_type, args.reg_covar, args.n_init = "full", 1e-5, 1
    del x
    scores = np.full(te_k.size, np.nan, dtype=np.float64)
    with threadpool_limits(limits=args.threads):
        for seed, phone in enumerate(vocab):
            te_idx, ref_idx = np.flatnonzero(te_p == phone), np.flatnonzero(ref_p == phone)
            if te_idx.size == 0:
                print(
                    f"[{seed + 1}/{len(vocab)}] {phone}: ref={ref_idx.size} test=0 (skip)",
                    flush=True,
                )
                continue
            t0 = time.monotonic()
            idx = ref_idx[np.argsort(ref_k[ref_idx])]
            gmm = _fit_phone(x_ref[idx], seed, args)
            ps = gmm.score_samples(x_test[te_idx].astype(np.float64))
            if not np.isfinite(ps).all():
                raise ValueError(f"Non-finite MixGoP scores for phone {phone!r}")
            scores[te_idx] = ps
            print(
                f"[{seed + 1}/{len(vocab)}] {phone}: references={ref_idx.size} k={gmm.n_components} test={te_idx.size} mean={ps.mean():.3f} ({time.monotonic() - t0:.2f}s)",
                flush=True,
            )
            del gmm, ps
            gc.collect()
    if not np.isfinite(scores).all():
        raise ValueError("Unscored or non-finite test rows remain")
    _write_csv_atomic(pathlib.Path(args.out_csv), te_k, scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
