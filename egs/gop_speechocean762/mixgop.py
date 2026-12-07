#!/usr/bin/env python3
"""Extract WavLM phone vectors, fit phone GMMs and predict canonical log density.

The default fit uses diagonal covariance. The standalone full-covariance runner
holds one phone model at a time. Both apply the training reference selection
in mix_reference.py and reduce components for sparse phones. Waveforms and
local encoder files must stay unchanged during a checkpointed extraction.
"""

from __future__ import annotations
import argparse, csv, hashlib, math, os, struct
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from mix_reference import reference_mask

SR, STRIDE, POOL, END_TOL_S = 16000, 320, "center", 0.03
META_KEYS, STR_COLS = (
    ("encoder_id", "encoder_revision", "layer", "pooling"),
    {"key", "utterance", "speaker", "phone", "wav"},
)


def _thread_ctx(threads: int):
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits(limits=threads) if threads > 0 else nullcontext()
    except ImportError:
        return nullcontext()


def _save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp := path.with_name(path.name + ".tmp"), "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _read_meta(npz, src: Path) -> dict:
    if missing := [f"meta_{k}" for k in META_KEYS if f"meta_{k}" not in npz]:
        raise ValueError(f"{src}: missing metadata {missing}")
    out = {
        k: int(npz[f"meta_{k}"].item()) if k == "layer" else str(npz[f"meta_{k}"].item())
        for k in META_KEYS
    }
    if any(k != "layer" and not out[k] for k in META_KEYS):
        raise ValueError(f"{src}: empty metadata value")
    return out


def _load_data(path: Path, req: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    if any(k not in data for k in req) or not (n := len(data[req[0]])):
        raise ValueError(f"{path}: missing required arrays or empty ({req})")
    for k in req:
        a = data[k]
        if (
            a.ndim != 1
            or len(a) != n
            or (k in STR_COLS and (a.dtype.kind != "U" or not np.all(np.char.str_len(a) > 0)))
        ):
            raise ValueError(f"{path}: invalid column {k!r} ({a.shape}, {a.dtype})")
    if len(set(data["key"].tolist())) != n:
        raise ValueError(f"{path}: duplicate keys")
    return data


def _align_embeddings(data: dict[str, np.ndarray], emb_path: Path) -> tuple[np.ndarray, dict]:
    emb = _load_data(emb_path, ("key",))
    meta, dk, ek, x = _read_meta(emb, emb_path), data["key"], emb["key"], emb.get("embeddings")
    if x is None or x.ndim != 2 or x.dtype.kind != "f" or x.shape[0] != len(ek) or x.shape[1] == 0:
        raise ValueError(f"{emb_path}: invalid embeddings")
    if len(dk) != len(ek) or set(dk.tolist()) != set(ek.tolist()):
        raise ValueError(f"Key mismatch between dataset and {emb_path}")
    if not np.array_equal(dk, ek):
        pos = {k: i for i, k in enumerate(ek.tolist())}
        x = x[np.fromiter((pos[k] for k in dk.tolist()), dtype=np.int64, count=len(dk))]
    if (bad := np.flatnonzero(~np.all(np.isfinite(x), axis=1))).size:
        raise ValueError(
            f"Non-finite embeddings for {bad.size} key(s), e.g. {dk[bad[:5]].tolist()}"
        )
    return x, meta


def _resolve_local_model_dir(model_arg: str, rev: str | None) -> Path | None:
    p = Path(model_arg)
    if not p.is_dir():
        return None
    rp = p.resolve()
    if not (rp / "config.json").is_file() and (rp / "snapshots").is_dir():
        ref = rp / "refs" / (rev or "main")
        cand = (
            rp
            / "snapshots"
            / (ref.read_text(encoding="utf-8").strip() if ref.is_file() else (rev or ""))
        )
        rp = cand.resolve() if cand.is_dir() and cand != rp / "snapshots" else rp
    return rp


def _local_model_fingerprint(model_dir: Path | None) -> str:
    """Stat-based identity of files in a local model directory (checkpoint only)."""
    if model_dir is None:
        return ""
    rp = model_dir.resolve()
    h = hashlib.sha256(b"mixgop-model-v1\0")
    rb = str(rp).encode("utf-8")
    h.update(f"{len(rb)}:".encode() + rb + b"\0")
    for p in sorted(f for f in rp.iterdir() if f.is_file()):
        st = p.stat()
        nb = p.name.encode("utf-8")
        h.update(
            f"{len(nb)}:".encode()
            + nb
            + f"\0{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}\n".encode()
        )
    return h.hexdigest()


def _input_fingerprint(
    keys: np.ndarray, wavs: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> str:
    """Hash key/wav/start/end plus stat (size, mtime_ns) once per unique wav.
    Assumes source wav and local model files are immutable within an extraction run.
    """
    h = hashlib.sha256(b"mixgop-input-v1\0")
    wav_list = wavs.tolist()
    for k, w, s, e in zip(keys.tolist(), wav_list, starts.tolist(), ends.tolist(), strict=True):
        kb, wb = k.encode("utf-8"), w.encode("utf-8")
        h.update(f"{len(kb)}:".encode() + kb + f"\0{len(wb)}:".encode() + wb + b"\0")
        h.update(struct.pack("<dd", 0.0 if s == 0.0 else float(s), 0.0 if e == 0.0 else float(e)))
    h.update(b"\0wavs\0")
    for w in sorted(set(wav_list)):
        st = os.stat(w)
        wb = w.encode("utf-8")
        h.update(
            f"{len(wb)}:".encode() + wb + f"\0{st.st_size}:{st.st_mtime_ns}:{st.st_ino}\n".encode()
        )
    return h.hexdigest()


def _read_str_scalar(npz, key: str) -> str | None:
    if key not in npz:
        return None
    arr = npz[key]
    return str(arr.item()) if arr.ndim == 0 and arr.dtype.kind == "U" else None


def _validate_intervals(
    starts: np.ndarray, ends: np.ndarray, wav_dur: float | None = None, utt: str = ""
) -> None:
    if (
        not (np.isfinite(starts).all() and np.isfinite(ends).all())
        or np.any(starts < 0)
        or np.any(ends <= starts)
    ):
        raise ValueError("Timestamps start/end must be finite with 0 <= start < end")
    if wav_dur is not None and (
        np.any(starts >= wav_dur) or np.any(ends > wav_dur + END_TOL_S + 1e-5)
    ):
        raise ValueError(
            f"Timestamps exceed wav duration ({wav_dur:.4f}s)"
            + (f" for utterance {utt!r}" if utt else "")
        )


def _load_encoder(model_arg: str, rev: str | None, layer_arg: int):
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    rp = _resolve_local_model_dir(model_arg, rev)
    src, kw = (
        (str(rp), {"local_files_only": True})
        if rp
        else (model_arg, {"revision": rev} if rev else {})
    )
    fe, model = (
        Wav2Vec2FeatureExtractor.from_pretrained(src, **kw),
        AutoModel.from_pretrained(src, **kw),
    )
    model.to(device="cpu", dtype=torch.float32)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    cfg = getattr(model, "config", None)
    n_states = (
        int(cfg.num_hidden_layers) + 1
        if getattr(cfg, "num_hidden_layers", None) is not None
        else None
    )
    if (n_states is not None and not (-n_states <= layer_arg < n_states)) or (
        layer_arg < 0 and n_states is None
    ):
        raise ValueError(f"Invalid --layer {layer_arg} for hidden states count {n_states}")
    layer, commit = (
        (layer_arg if layer_arg >= 0 else n_states + layer_arg),
        getattr(cfg, "_commit_hash", None),
    )
    if rp and rp.parent.name == "snapshots" and rp.parent.parent.name.startswith("models--"):
        enc_id, enc_rev = (
            rp.parent.parent.name[8:].replace("--", "/"),
            str(rev or commit or rp.name),
        )
    elif rp:
        h = hashlib.sha256()
        for f in sorted(p for p in rp.iterdir() if p.is_file()):
            h.update(
                f"{f.name}:{f.stat().st_size}\n".encode()
                + (f.read_bytes() if f.suffix == ".json" and f.stat().st_size <= 2_000_000 else b"")
            )
        enc_id, enc_rev = str(rp), str(rev or commit or f"local-sha256:{h.hexdigest()[:16]}")
    else:
        enc_id, enc_rev = str(src), str(commit or rev or "unspecified")
    return (
        fe,
        model,
        {"encoder_id": enc_id, "encoder_revision": enc_rev, "layer": layer, "pooling": POOL},
    )


def cmd_extract(args: argparse.Namespace) -> None:
    if args.threads <= 0 or args.checkpoint_every < 0:
        raise ValueError("--threads must be > 0 and --checkpoint-every >= 0")
    data = _load_data(args.data_npz, ("key", "utterance", "wav", "start", "end"))
    keys, wavs = data["key"], data["wav"]
    starts, ends = np.asarray(data["start"], np.float64), np.asarray(data["end"], np.float64)
    _validate_intervals(starts, ends)
    utt_rows, utt_wav = {}, {}
    for i, (u, w) in enumerate(zip(data["utterance"].tolist(), wavs.tolist())):
        if utt_wav.setdefault(u, w) != w:
            raise ValueError(f"Utterance {u!r} maps to multiple wav paths")
        utt_rows.setdefault(u, []).append(i)
    input_fp = _input_fingerprint(keys, wavs, starts, ends)
    model_fp = _local_model_fingerprint(_resolve_local_model_dir(args.model, args.revision))
    import soundfile as sf, torch

    torch.set_num_threads(args.threads)
    fe, model, meta = _load_encoder(args.model, args.revision, args.layer)
    meta_arrs = {
        f"meta_{k}": np.array(int(meta[k]), np.int64)
        if k == "layer"
        else np.array(str(meta[k]), str)
        for k in META_KEYS
    }
    ckpt_arrs = {"ckpt_input_fp": np.array(input_fp, str), "ckpt_model_fp": np.array(model_fp, str)}
    ckpt, embs, since = args.embedding_npz.with_name(args.embedding_npz.name + ".ckpt.npz"), None, 0
    if ckpt.is_file():
        try:
            with np.load(ckpt, allow_pickle=False) as z:
                if (
                    _read_meta(z, ckpt) == meta
                    and _read_str_scalar(z, "ckpt_input_fp") == input_fp
                    and _read_str_scalar(z, "ckpt_model_fp") == model_fp
                    and "key" in z
                    and np.array_equal(z["key"], keys)
                    and "embeddings" in z
                    and (ce := z["embeddings"]).ndim == 2
                    and ce.dtype.kind == "f"
                    and ce.shape[0] == len(keys)
                    and ce.shape[1] > 0
                ):
                    embs = ce.astype(np.float32, copy=True)
        except Exception:
            pass
        if embs is None:
            ckpt.unlink(missing_ok=True)
    for u, idxs in utt_rows.items():
        if embs is not None and np.all(np.isfinite(embs[idxs])):
            continue
        wav, sr = sf.read(utt_wav[u], dtype="float32", always_2d=False)
        wav = wav[:, 0] if wav.ndim == 2 and wav.shape[1] == 1 else wav
        if sr != SR or wav.ndim != 1 or wav.size == 0 or not np.isfinite(wav).all():
            raise ValueError(
                f"Expected finite {SR} Hz mono audio: {utt_wav[u]} (sr={sr}, shape={wav.shape})"
            )
        _validate_intervals(starts[idxs], ends[idxs], wav.size / SR, u)
        inp = {
            k: v.to(device="cpu", dtype=torch.float32 if v.is_floating_point() else v.dtype)
            for k, v in fe(wav, sampling_rate=SR, return_tensors="pt").items()
        }
        with torch.inference_mode():
            hs_all = model(**inp, output_hidden_states=True).hidden_states
            if hs_all is None or meta["layer"] >= len(hs_all):
                raise ValueError(f"Model did not return hidden_states[{meta['layer']}]")
            hs = hs_all[meta["layer"]][0].detach().to(device="cpu", dtype=torch.float32).numpy()
        if hs.ndim != 2 or hs.shape[0] == 0 or (embs is not None and hs.shape[1] != embs.shape[1]):
            raise ValueError(f"Invalid hidden state shape {hs.shape} for {u!r}")
        embs = np.full((len(keys), hs.shape[1]), np.nan, dtype=np.float32) if embs is None else embs
        fis = np.clip(
            np.floor(0.5 * (starts[idxs] + ends[idxs]) * SR / STRIDE), 0, hs.shape[0] - 1
        ).astype(np.int64)
        if not np.isfinite(pooled := hs[fis]).all():
            raise ValueError(f"Non-finite pooled embeddings in utterance {u!r}")
        embs[idxs] = pooled
        del hs_all, hs, pooled, inp, wav
        if args.checkpoint_every and (since := since + 1) >= args.checkpoint_every:
            _save_npz(ckpt, key=keys, embeddings=embs, **meta_arrs, **ckpt_arrs)
            since = 0
    if embs is None or not np.isfinite(embs).all():
        raise ValueError("Extraction incomplete or produced non-finite embeddings")
    _save_npz(args.embedding_npz, key=keys, embeddings=embs, **meta_arrs)
    ckpt.unlink(missing_ok=True)
    print(
        f"Extracted {embs.shape[0]}x{embs.shape[1]} embeddings (layer={meta['layer']}, rev={meta['encoder_revision']})."
    )


def _fit_phone(x, seed, args):
    from sklearn.mixture import GaussianMixture

    if len(x) > args.max_samples:
        x = x[np.random.default_rng(seed=seed).permutation(len(x))[: args.max_samples]]
    x = np.asarray(x, dtype=np.float64)
    k = max(1, min(args.n_components, len(np.unique(x, axis=0))))
    return GaussianMixture(
        n_components=k,
        covariance_type=args.covariance_type,
        random_state=seed,
        n_init=args.n_init,
        reg_covar=args.reg_covar,
    ).fit(x)


def cmd_fit(args: argparse.Namespace) -> None:
    if (
        args.n_components <= 0
        or args.n_init <= 0
        or not (math.isfinite(args.reg_covar) and args.reg_covar > 0)
    ):
        raise ValueError("GMM hyperparameters must be positive")
    if args.max_samples < 2:
        raise ValueError("--max-samples must be >= 2 for GaussianMixture")
    data = _load_data(args.train_npz, ("key", "utterance", "speaker", "phone", "utterance_total"))
    aligned, meta = _align_embeddings(data, args.train_emb_npz)
    eligible = reference_mask(data)
    if not eligible.any():
        raise ValueError("Invalid utterance_total or no train tokens with utterance_total >= 9")
    import joblib

    phones, models, missing, reduced = data["phone"], {}, [], []
    with _thread_ctx(args.threads):
        for seed, phone in enumerate(all_phones := sorted(set(phones.tolist()))):
            idx = np.flatnonzero(eligible & (phones == phone))
            if len(idx) < 2:
                missing.append(phone)
                continue
            x = aligned[idx[np.argsort(data["key"][idx])]]
            model = _fit_phone(x, seed, args)
            if model.n_components < args.n_components:
                reduced.append((phone, len(x), model.n_components))
            models[phone] = model
    if not models:
        raise ValueError(
            "No phone has at least 2 eligible training samples for GaussianMixture "
            f"(skipped {len(missing)}/{len(all_phones)} phones)"
        )
    payload = {
        "metadata": meta,
        "embedding_dim": int(aligned.shape[1]),
        "train_speakers": sorted(set(data["speaker"].tolist())),
        "train_utterances": sorted(set(data["utterance"].tolist())),
        "covariance_type": args.covariance_type,
        "coverage": {
            "total": len(all_phones),
            "covered": len(models),
            "missing": missing,
            "reduced": reduced,
        },
        "models": models,
    }
    args.model_joblib.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, tmp := args.model_joblib.with_name(args.model_joblib.name + ".tmp"))
    os.replace(tmp, args.model_joblib)
    print(
        f"Fitted {len(models)}/{len(all_phones)} phone GMMs (eligible={int(eligible.sum())}/{len(eligible)}, cov={args.covariance_type})."
    )
    if reduced or missing:
        print(
            f"Coverage notes: reduced={[f'{p}({n}->{k})' for p, n, k in reduced]}, missing={missing}"
        )


def cmd_predict(args: argparse.Namespace) -> None:
    import joblib

    payload = joblib.load(args.model_joblib)
    if not isinstance(payload, dict) or not {
        "metadata",
        "models",
        "train_speakers",
        "embedding_dim",
    } <= set(payload):
        raise ValueError(f"Invalid MixGOP model artifact: {args.model_joblib}")
    data = _load_data(args.test_npz, ("key", "utterance", "speaker", "phone"))
    aligned, test_meta = _align_embeddings(data, args.test_emb_npz)
    diffs = [
        f"{k}: {payload['metadata'].get(k)!r}!={test_meta.get(k)!r}"
        for k in META_KEYS
        if payload["metadata"].get(k) != test_meta.get(k)
    ]
    if diffs or aligned.shape[1] != int(payload["embedding_dim"]):
        raise ValueError(
            "Model/test metadata mismatch: "
            + "; ".join(diffs or [f"dim {aligned.shape[1]}!={payload['embedding_dim']}"])
        )
    if overlap := sorted(set(payload["train_speakers"]).intersection(data["speaker"].tolist())):
        raise ValueError(f"Train/test speaker overlap ({len(overlap)}): {overlap[:10]}")
    if overlap := set(payload["train_utterances"]).intersection(data["utterance"].tolist()):
        raise ValueError(f"Train/test utterance overlap ({len(overlap)})")
    if unseen := sorted(set(data["phone"].tolist()) - set(payload["models"])):
        raise ValueError(f"Test set contains unseen phone(s): {unseen}")
    models, phones, scores = (
        payload["models"],
        data["phone"],
        np.empty(len(data["phone"]), dtype=np.float64),
    )
    with _thread_ctx(args.threads):
        for p in sorted(set(phones.tolist())):
            idx = np.flatnonzero(phones == p)
            scores[idx] = models[p].score_samples(np.asarray(aligned[idx], dtype=np.float64))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite MixGOP scores produced")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(
        tmp := args.out_csv.with_name(args.out_csv.name + ".tmp"), "w", newline="", encoding="utf-8"
    ) as fh:
        csv.writer(fh, lineterminator="\n").writerows(
            [
                ["key", "mixgop"],
                *((k, repr(float(s))) for k, s in zip(data["key"].tolist(), scores.tolist())),
            ]
        )
    os.replace(tmp, args.out_csv)
    print(f"Wrote {len(scores)} MixGOP scores to {args.out_csv}.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="MixGOP WavLM+GMM pipeline for SpeechOcean762.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, arg_defs in [
        (
            "extract",
            cmd_extract,
            (
                ("data_npz", {"type": Path}),
                ("embedding_npz", {"type": Path}),
                ("--model", {"default": "microsoft/wavlm-large"}),
                ("--revision", {"default": None}),
                ("--layer", {"type": int, "default": 24}),
                ("--threads", {"type": int, "default": 4}),
                ("--checkpoint-every", {"type": int, "default": 250}),
            ),
        ),
        (
            "fit",
            cmd_fit,
            (
                ("train_npz", {"type": Path}),
                ("train_emb_npz", {"type": Path}),
                ("model_joblib", {"type": Path}),
                ("--covariance-type", {"choices": ("diag", "full"), "default": "diag"}),
                ("--n-components", {"type": int, "default": 32}),
                ("--max-samples", {"type": int, "default": 512}),
                ("--n-init", {"type": int, "default": 1}),
                ("--reg-covar", {"type": float, "default": 1e-5}),
                ("--threads", {"type": int, "default": 4}),
            ),
        ),
        (
            "predict",
            cmd_predict,
            (
                ("model_joblib", {"type": Path}),
                ("test_npz", {"type": Path}),
                ("test_emb_npz", {"type": Path}),
                ("out_csv", {"type": Path}),
                ("--threads", {"type": int, "default": 4}),
            ),
        ),
    ]:
        sp = sub.add_parser(name)
        for flag, kw in arg_defs:
            sp.add_argument(flag, **kw)
        sp.set_defaults(func=fn)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
