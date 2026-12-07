"""Build validated Stage 14 phone-level NPZ datasets from SpeechOcean762 shards."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import wave

import numpy as np

from kaldi_rust.feature_cli import _objects
from kaldi_rust.posterior_cli import iter_posteriors
from kaldi_rust.vector_tools_cli import _float_vector

FRAME_SHIFT = 0.03
NON_LEXICAL = frozenset(("SIL", "SPN"))


def _finite(value, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(float(value))
    ):
        raise ValueError(f"invalid {label}: {value!r}")
    return float(value)


def _require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"missing file: {path}")
    return path


def read_pairs(path):
    pairs = {}
    for line in (ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()):
        parts = line.split()
        if len(parts) != 2 or parts[0] in pairs:
            raise ValueError(f"invalid or duplicate entry in {path}: {line!r}")
        pairs[parts[0]] = parts[1]
    if not pairs:
        raise ValueError(f"empty table: {path}")
    return pairs


def read_ali_lengths(ali_bin, model_file, ali_path):
    cmd = [
        str(ali_bin),
        "--write-lengths=true",
        str(model_file),
        f"ark:{_require_file(ali_path)}",
        "ark,t:-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ali-to-phones failed on {ali_path}: {proc.stderr.strip()}")
    out = {}
    for line in (ln.strip() for ln in proc.stdout.splitlines() if ln.strip()):
        parts = line.split(None, 1)
        if len(parts) != 2 or parts[0] in out:
            raise ValueError(f"invalid or duplicate ali-to-phones line in {ali_path}: {line!r}")
        body = parts[1][:-1] if parts[1].endswith(";") else parts[1]
        segs = [tuple(map(int, chunk.split())) for chunk in body.split(";")]
        if not segs or any(len(s) != 2 or s[1] <= 0 for s in segs):
            raise ValueError(f"malformed phone/length pairs for {parts[0]!r}: {parts[1]!r}")
        out[parts[0]] = segs
    if not out:
        raise ValueError(f"empty ali-to-phones output for {ali_path}")
    return out


def read_shard_archives(shard, ali_bin, model_file):
    ali = read_ali_lengths(ali_bin, model_file, shard / "ali")
    gop_path, feat_path = _require_file(shard / "rust.gop"), _require_file(shard / "rust.features")
    gop = {}
    for utt, post in iter_posteriors("ark:" + str(gop_path)):
        items = list(post)
        if utt in gop or not items or any(len(entry) != 1 for entry in items):
            raise ValueError(f"invalid or duplicate GOP sequence for {utt!r} in {gop_path}")
        gop[utt] = [(int(entry[0][0]), float(entry[0][1])) for entry in items]
    feats, feat_dim = {}, None
    for fkey, vec_obj in _objects("ark:" + str(feat_path), _float_vector):
        utt, sep, idx_s = fkey.rpartition(".")
        if (
            not sep
            or not utt
            or not (idx_s.isascii() and idx_s.isdigit())
            or (len(idx_s) > 1 and idx_s[0] == "0")
        ):
            raise ValueError(f"malformed feature key {fkey!r} in {feat_path}")
        udict, idx = feats.setdefault(utt, {}), int(idx_s)
        if idx in udict:
            raise ValueError(f"duplicate feature key {fkey!r} in {feat_path}")
        arr = np.asarray(vec_obj.values(), dtype=np.float64)
        if (
            arr.ndim != 1
            or arr.size < 2
            or not np.isfinite(arr[0])
            or not float(arr[0]).is_integer()
        ):
            raise ValueError(f"invalid feature vector for {fkey!r}: shape={arr.shape}")
        if feat_dim is not None and arr.size - 1 != feat_dim:
            raise ValueError(
                f"inconsistent feature width at {fkey!r}: {arr.size - 1} != {feat_dim}"
            )
        feat_dim = arr.size - 1
        udict[idx] = (int(arr[0]), arr[1:].copy())
    if not gop or feat_dim is None or ali.keys() != gop.keys() or ali.keys() != feats.keys():
        raise ValueError(f"archive key mismatch or empty archive in shard {shard}")
    return ali, gop, feats, feat_dim


def load_ratings(corpus, utts):
    raw = json.loads((corpus / "resource/scores.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("scores.json must be a JSON object")
    totals, phones_by_utt = {}, {}
    for utt in sorted(utts):
        entry = raw.get(utt)
        if (
            not isinstance(entry, dict)
            or "total" not in entry
            or not isinstance(entry.get("words"), list)
        ):
            raise ValueError(f"missing or malformed ratings for {utt!r}")
        totals[utt] = _finite(entry["total"], f"utterance_total[{utt}]")
        expected = []
        for wi, word in enumerate(entry["words"]):
            if (
                not isinstance(word, dict)
                or not isinstance(word.get("phones"), list)
                or not isinstance(word.get("phones-accuracy"), list)
            ):
                raise ValueError(f"malformed word ratings at {utt}:{wi}")
            for pi, (canon, acc) in enumerate(
                zip(word["phones"], word["phones-accuracy"], strict=True)
            ):
                sym = re.sub(r"[012]$", "", canon) if isinstance(canon, str) else ""
                if not sym or sym != sym.upper() or sym[-1] in "012":
                    raise ValueError(f"invalid canonical phone at {utt}:{wi}:{pi}: {canon!r}")
                expected.append((wi, pi, sym, _finite(acc, f"human_accuracy[{utt}:{wi}:{pi}]")))
        if not expected:
            raise ValueError(f"no rated phones for {utt!r}")
        phones_by_utt[utt] = expected
    return totals, phones_by_utt


def build_dataset(corpus, split, shards, model_file, kaldi_root):
    corpus, shards = corpus.resolve(), shards.resolve()
    model_file, ali_bin = (
        _require_file(model_file.resolve()),
        _require_file(kaldi_root.resolve() / "src/bin/ali-to-phones"),
    )
    if (shards / "split").exists() and (shards / "split").read_text(
        encoding="utf-8"
    ).strip() != split:
        raise ValueError(f"shards split marker does not match {split!r}")
    shard_dirs = sorted(
        (d for d in shards.iterdir() if d.is_dir() and d.name.isdigit()), key=lambda d: int(d.name)
    )
    if not shard_dirs or [int(d.name) for d in shard_dirs] != list(range(len(shard_dirs))):
        raise ValueError(f"invalid shard directories in {shards}")
    utt2spk, raw_waves = (
        read_pairs(corpus / split / "utt2spk"),
        read_pairs(corpus / split / "wav.scp"),
    )
    if utt2spk.keys() != raw_waves.keys():
        raise ValueError(f"{split} utt2spk and wav.scp utterance sets differ")
    waves = {u: _require_file((corpus / rel).resolve()) for u, rel in raw_waves.items()}
    totals, ratings = load_ratings(corpus, set(waves))
    raw_map, raw_pure = read_pairs(shards / "map"), read_pairs(shards / "pure.txt")
    phone_map, pure = (
        {int(s): int(d) for s, d in raw_map.items()},
        {int(i): s for s, i in raw_pure.items()},
    )
    if len(phone_map) != len(raw_map) or len(pure) != len(raw_pure):
        raise ValueError(f"duplicate numeric phone id in {shards}/map or pure.txt")
    per_utt, global_dim = {}, None
    for shard in shard_dirs:
        ali, gop, feats, dim = read_shard_archives(shard, ali_bin, model_file)
        if global_dim is not None and dim != global_dim:
            raise ValueError(f"feature width mismatch in shard {shard}: {dim} != {global_dim}")
        global_dim = dim
        if (shard / "wav.scp").exists():
            sw = read_pairs(shard / "wav.scp")
            if sw.keys() != ali.keys() or any(
                u not in waves or Path(p).resolve() != waves[u] for u, p in sw.items()
            ):
                raise ValueError(f"shard wav.scp mismatch in {shard}")
        for utt, segs in ali.items():
            if utt not in waves or utt in per_utt:
                raise ValueError(f"unexpected or duplicate utterance {utt!r} in shard {shard}")
            gops, ufeats = gop[utt], feats[utt]
            if len(segs) != len(gops) or len(segs) != len(ufeats):
                raise ValueError(
                    f"segment count mismatch for {utt!r}: {len(segs)}, {len(gops)}, {len(ufeats)}"
                )
            with wave.open(str(waves[utt]), "rb") as wf:
                rate, nframes = wf.getframerate(), wf.getnframes()
            if rate <= 0 or nframes <= 0:
                raise ValueError(f"invalid wav metadata for {waves[utt]}: {rate}, {nframes}")
            dur, frame_off, lexical = nframes / rate, 0, []
            for idx, ((orig_id, n_frames), (gop_id, gop_val)) in enumerate(
                zip(segs, gops, strict=True)
            ):
                if idx not in ufeats or orig_id not in phone_map or phone_map[orig_id] not in pure:
                    raise ValueError(f"missing feature or unmapped phone at {utt}.{idx}")
                mapped_id, (feat_id, feat_vec) = phone_map[orig_id], ufeats[idx]
                if gop_id != mapped_id or feat_id != mapped_id:
                    raise ValueError(
                        f"phone id mismatch at {utt}.{idx}: {mapped_id}, {gop_id}, {feat_id}"
                    )
                start, frame_off = frame_off * FRAME_SHIFT, frame_off + n_frames
                end, sym = min(frame_off * FRAME_SHIFT, dur), pure[mapped_id]
                if sym in NON_LEXICAL:
                    continue
                if start < 0.0 or end <= start:
                    raise ValueError(
                        f"empty lexical span at {utt}.{idx}: [{start}, {end}] (wav={dur})"
                    )
                lexical.append((sym, start, end, _finite(gop_val, f"gop[{utt}.{idx}]"), feat_vec))
            per_utt[utt] = lexical
    if per_utt.keys() != waves.keys():
        raise ValueError(
            f"split coverage mismatch for {split}: got {len(per_utt)} of {len(waves)} utterances"
        )
    rows = []
    for utt in sorted(waves):
        expected, lexical = ratings[utt], per_utt[utt]
        if len(lexical) != len(expected):
            raise ValueError(
                f"lexical phone count mismatch for {utt!r}: {len(lexical)} vs {len(expected)}"
            )
        spk, wav_s, total = utt2spk[utt], str(waves[utt]), totals[utt]
        for (sym, start, end, gop_val, feat_vec), (wi, pi, exp_sym, acc) in zip(
            lexical, expected, strict=True
        ):
            if sym != exp_sym:
                raise ValueError(
                    f"phone symbol mismatch at {utt}:{wi}:{pi}: {sym!r} vs {exp_sym!r}"
                )
            rows.append(
                (
                    f"{utt}:{wi}:{pi}",
                    utt,
                    spk,
                    sym,
                    wav_s,
                    start,
                    end,
                    acc,
                    total,
                    gop_val,
                    feat_vec,
                )
            )
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError("empty or duplicated output keys")
    cols = (
        "key",
        "utterance",
        "speaker",
        "phone",
        "wav",
        "start",
        "end",
        "human_accuracy",
        "utterance_total",
        "gop",
    )
    return {
        **{
            c: np.asarray([r[i] for r in rows], dtype="U" if i < 5 else np.float64)
            for i, c in enumerate(cols)
        },
        "features": np.stack([r[10] for r in rows], axis=0).astype(np.float64, copy=False),
    }


def atomic_save_npz(out_path, arrays):
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=out_path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "split", "shards", "model_file", "kaldi_root", "out_npz"):
        parser.add_argument(
            name,
            metavar=name.upper(),
            **({"choices": ("train", "test")} if name == "split" else {"type": Path}),
        )
    args = parser.parse_args(argv)
    arrays = build_dataset(args.corpus, args.split, args.shards, args.model_file, args.kaldi_root)
    atomic_save_npz(args.out_npz, arrays)
    print(
        json.dumps(
            dict(
                split=args.split,
                utterances=len(set(arrays["utterance"].tolist())),
                phones=int(arrays["key"].shape[0]),
                feature_dim=int(arrays["features"].shape[1]),
            )
        )
    )


if __name__ == "__main__":
    main()
