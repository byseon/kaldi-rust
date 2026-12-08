"""Blind pronunciation-error prompt/gold JSONL adapters (English & Korean)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
import numpy as np

try:
    from . import korean_data
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import korean_data

PROMPT_KEYS = frozenset({"utterance_id", "audio", "text", "language"})


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _validate_and_write(output_dir: Path, dev: list, test: list) -> dict[str, int]:
    if not dev or not test:
        raise ValueError("Both dev and test splits must be non-empty")
    splits = {}
    for name, items in (("dev", dev), ("test", test)):
        ordered = sorted(items, key=lambda pair: pair[0]["utterance_id"])
        ids, spks = set(), set()
        for prompt, gold in ordered:
            uid, spk = prompt.get("utterance_id"), gold.get("speaker")
            if (
                set(prompt) != PROMPT_KEYS
                or uid != gold.get("utterance_id")
                or not uid
                or not spk
                or uid in ids
            ):
                raise ValueError(f"Invalid or duplicate record in {name}: {uid!r}")
            ids.add(uid)
            spks.add(spk)
        splits[name] = (ordered, ids, spks)
    if (splits["dev"][1] & splits["test"][1]) or (splits["dev"][2] & splits["test"][2]):
        raise ValueError("Utterance ID or speaker overlap between dev and test")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("dev", "test"):
        for suffix, idx in (("prompts", 0), ("gold", 1)):
            path = output_dir / f"{name}.{suffix}.jsonl"
            tmp = path.with_suffix(".jsonl.tmp")
            try:
                tmp.write_text(
                    "".join(
                        json.dumps(x[idx], ensure_ascii=False) + "\n"
                        for x in splits[name][0]
                    ),
                    encoding="utf-8",
                )
                tmp.replace(path)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
    return {
        "dev_utterances": len(splits["dev"][1]),
        "test_utterances": len(splits["test"][1]),
        "dev_speakers": len(splits["dev"][2]),
        "test_speakers": len(splits["test"][2]),
    }


def _read_kaldi_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8-sig") as f:
        for lineno, raw in enumerate(f, 1):
            if line := raw.strip():
                parts = line.split(None, 1)
                if len(parts) != 2 or not (val := parts[1].strip()) or parts[0] in out:
                    raise ValueError(f"Malformed or duplicate entry at {path}:{lineno}")
                out[parts[0]] = val
    if not out:
        raise ValueError(f"Empty mapping file: {path}")
    return out


def _english_gold_words(scores: dict, uid: str) -> list[dict]:
    entry = scores.get(uid)
    if (
        not isinstance(entry, dict)
        or not isinstance(words := entry.get("words"), list)
        or not words
    ):
        raise ValueError(f"Missing or invalid scores.json words for {uid}")
    out = []
    for w in words:
        if not isinstance(w, dict) or not (
            isinstance(wt := w.get("text"), str)
            and wt
            and isinstance(ps := w.get("phones"), list)
            and isinstance(accs := w.get("phones-accuracy"), list)
            and len(ps) == len(accs)
        ):
            raise ValueError(f"Invalid word/phones in scores.json for {uid}")
        if any(
            not (
                isinstance(p, str)
                and p
                and not isinstance(a, bool)
                and isinstance(a, (int, float))
                and math.isfinite(a)
            )
            for p, a in zip(ps, accs)
        ):
            raise ValueError(f"Invalid phone/accuracy in scores.json for {uid}")
        out.append(
            {
                "word": wt,
                "phones": [{"phone": p, "error": a < 2} for p, a in zip(ps, accs)],
            }
        )
    return out


def build_english(
    corpus: str | Path, output_dir: str | Path, per_speaker: int = 1
) -> dict[str, int]:
    if per_speaker < 1:
        raise ValueError("--per-speaker must be >= 1")
    cpath = Path(corpus)
    scores = json.loads(
        (cpath / "resource" / "scores.json").read_text(encoding="utf-8-sig")
    )
    if not isinstance(scores, dict):
        raise ValueError("scores.json must be a JSON object")
    built = {}
    for dst, src in (("dev", "train"), ("test", "test")):
        sdir = cpath / src
        wavs, texts, utt2spk = (
            _read_kaldi_map(sdir / n) for n in ("wav.scp", "text", "utt2spk")
        )
        if not (set(wavs) == set(texts) == set(utt2spk)):
            raise ValueError(f"Key mismatch across wav.scp/text/utt2spk in {sdir}")
        by_spk: dict[str, list[str]] = {}
        for uid, spk in utt2spk.items():
            by_spk.setdefault(spk, []).append(uid)
        items = []
        for uid in sorted(
            u for utts in by_spk.values() for u in sorted(utts)[:per_speaker]
        ):
            audio = p if (p := Path(wavs[uid])).is_absolute() else cpath / p
            if not audio.is_file():
                raise FileNotFoundError(f"Missing audio for {uid}: {audio}")
            prompt = {
                "utterance_id": uid,
                "audio": str(audio.resolve()),
                "text": texts[uid],
                "language": "en",
            }
            gold = {
                "utterance_id": uid,
                "speaker": utt2spk[uid],
                "language": "en",
                "words": _english_gold_words(scores, uid),
            }
            items.append((prompt, gold))
        built[dst] = items
    return _validate_and_write(Path(output_dir), built["dev"], built["test"])


def _load_npz_map(npz_path: Path) -> dict[str, tuple[str, str]]:
    with np.load(npz_path, allow_pickle=False) as npz:
        if missing := {"key", "utterance", "wav"} - set(npz.files):
            raise ValueError(f"{npz_path} missing required keys: {sorted(missing)}")
        keys, utts, wavs = npz["key"], npz["utterance"], npz["wav"]
    if not (
        keys.ndim == utts.ndim == wavs.ndim == 1 and len(keys) == len(utts) == len(wavs)
    ) or any(a.dtype.kind not in ("U", "S", "T") for a in (keys, utts, wavs)):
        raise ValueError(
            f"{npz_path} requires 1D string arrays of equal length for (key, utterance, wav)"
        )
    out: dict[str, tuple[str, str]] = {}
    for rk, ru, rw in zip(keys, utts, wavs):
        key, utt, wav = (
            (v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v)).strip()
            for v in (rk, ru, rw)
        )
        key, utt = _nfc(key), _nfc(utt)
        if not key or not utt or not wav or key in out:
            raise ValueError(f"{npz_path} invalid or duplicate entry for key {key!r}")
        out[key] = (utt, wav)
    return out


def _resolve_probe_wav(probe_dir: Path, raw_wav: str, utt_id: str) -> Path:
    base = PurePosixPath(raw_wav.replace("\\", "/")).name
    if base in {"", ".", ".."}:
        raise ValueError(f"Invalid recorded wav path for {utt_id}: {raw_wav!r}")
    for candidate in (probe_dir / "wavs" / base, Path(raw_wav)):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Missing wav for {utt_id}: {probe_dir / 'wavs' / base} / {raw_wav}"
    )


def _load_korean_group(
    labels_zip: Path, probe_dir: Path, lex: dict[str, tuple[str, ...]]
) -> list:
    labels, dup_ids = {}, set()
    for r in korean_data.read_labels(labels_zip):
        if (uid := _nfc(str(r["id"]))) in labels:
            dup_ids.add(uid)
        labels.setdefault(uid, r)
    npz_map, csv_path, req = (
        _load_npz_map(probe_dir / "test.npz"),
        probe_dir / "probe.csv",
        {"pair", "key", "case"},
    )
    by_pair: dict[str, list[tuple[bool, dict, dict]]] = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not req.issubset(reader.fieldnames):
            raise ValueError(f"{csv_path} missing required columns: {sorted(req)}")
        for lineno, row in enumerate(reader, 2):
            if None in row or any(row[c] is None for c in req):
                raise ValueError(f"Malformed CSV row {lineno} in {csv_path}")
            pid, key, case_s = (
                row["pair"].strip(),
                _nfc(row["key"].strip()),
                row["case"].strip(),
            )
            parts = key.rsplit(":", 2)
            if (
                not pid
                or case_s not in {"0", "1"}
                or len(parts) != 3
                or not all(p.isascii() and p.isdigit() for p in parts[1:])
            ):
                raise ValueError(f"Invalid pair/key/case at {csv_path}:{lineno}")
            key_utt, wi, pi = parts[0], int(parts[1]), int(parts[2])
            if (
                (mapped := npz_map.get(key)) is None
                or key_utt != mapped[0]
                or mapped[0] in dup_ids
                or mapped[0] not in labels
            ):
                raise ValueError(
                    f"Missing/mismatched test.npz or label entry for {key!r}"
                )
            utt_id, raw_wav = mapped
            lbl, pwords = labels[utt_id], tuple(labels[utt_id]["prompt"])
            if not (
                0 <= wi < len(pwords)
                and (tphones := lex.get(pwords[wi]))
                and 0 <= pi < len(tphones)
            ):
                raise ValueError(f"Target ({wi}, {pi}) out of bounds for {utt_id}")
            is_case, audio = (
                case_s == "1",
                _resolve_probe_wav(probe_dir, raw_wav, utt_id),
            )
            prompt = {
                "utterance_id": utt_id,
                "audio": str(audio),
                "text": " ".join(pwords),
                "language": "ko",
            }
            words = [
                {
                    "word": w,
                    "phones": [
                        {"phone": p, "error": is_case if i == wi and j == pi else None}
                        for j, p in enumerate(lex.get(w, ()))
                    ],
                }
                for i, w in enumerate(pwords)
            ]
            gold = {
                "utterance_id": utt_id,
                "speaker": str(lbl["speaker"]),
                "language": "ko",
                "words": words,
            }
            by_pair.setdefault(pid, []).append((is_case, prompt, gold))
    if not by_pair:
        raise ValueError(f"No probe rows in {csv_path}")
    pairs = []
    for pid, ms in by_pair.items():
        if len(ms) != 2 or {m[0] for m in ms} != {True, False}:
            raise ValueError(
                f"Pair {pid!r} in {csv_path} requires exact two rows with opposite labels"
            )
        pairs.append((ms[0][1:], ms[1][1:]) if ms[0][0] else (ms[1][1:], ms[0][1:]))
    return pairs


def build_korean(
    output_dir: str | Path,
    groups: Sequence[tuple[str | Path, str | Path]],
    dictionary: str | Path,
) -> dict[str, int]:
    if not groups or not (lex := korean_data.read_lex(dictionary)):
        raise ValueError("Require at least one --group and a non-empty --dictionary")
    pairs, seen_utts = [], set()
    for labels_zip, probe_dir in groups:
        for pair in _load_korean_group(Path(labels_zip), Path(probe_dir), lex):
            for prompt, _ in pair:
                if (uid := prompt["utterance_id"]) in seen_utts:
                    raise ValueError(
                        f"Duplicate utterance_id across Korean probes: {uid}"
                    )
                seen_utts.add(uid)
            pairs.append(pair)
    parent, spk_owner, comps = list(range(len(pairs))), {}, {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, (c0, c1) in enumerate(pairs):
        for spk in (c0[1]["speaker"], c1[1]["speaker"]):
            parent[find(spk_owner.setdefault(spk, i))] = find(i)
    for i, pair in enumerate(pairs):
        comps.setdefault(find(i), []).append(pair)
    if len(comps) < 2:
        raise ValueError(f"Need >= 2 speaker-disjoint components (got {len(comps)})")

    def comp_key(comp: list) -> tuple[str, list[str]]:
        uids = sorted(item[0]["utterance_id"] for pair in comp for item in pair)
        return hashlib.sha256("\0".join(uids).encode("utf-8")).hexdigest(), uids

    ordered = sorted(comps.values(), key=comp_key)
    total, dev_c, test_c, dev_p = len(pairs), [], [], 0
    for comp in ordered:
        if (
            len(dev_c) + 1 < len(ordered)
            and 2 * (dev_p + len(comp)) <= total
            and abs(3 * (dev_p + len(comp)) - total) < abs(3 * dev_p - total)
        ):
            dev_c.append(comp)
            dev_p += len(comp)
        else:
            test_c.append(comp)
    dev = [item for comp in dev_c for pair in comp for item in pair]
    test = [item for comp in test_c for pair in comp for item in pair]
    summary = _validate_and_write(Path(output_dir), dev, test)
    return {
        **summary,
        "pairs": total,
        "components": len(ordered),
        "dev_pairs": dev_p,
        "test_pairs": total - dev_p,
        "dev_components": len(dev_c),
        "test_components": len(test_c),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Build blind prompt and offline gold JSONL splits for English and Korean."
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    en = sub.add_parser(
        "english",
        help="Export official SpeechOcean762 train->dev and test->test splits.",
    )
    en.add_argument("corpus", help="Path to official SpeechOcean762 corpus directory.")
    en.add_argument(
        "output_dir", help="Output directory for dev/test prompt and gold JSONL files."
    )
    en.add_argument(
        "--per-speaker",
        type=int,
        default=1,
        help="First N utterances per speaker (default: 1).",
    )
    ko = sub.add_parser(
        "korean",
        help="Export matched Korean M3.4 probe splits with speaker-disjoint dev (~1/3) and test.",
    )
    ko.add_argument(
        "output_dir", help="Output directory for dev/test prompt and gold JSONL files."
    )
    ko.add_argument(
        "--group",
        action="append",
        nargs=2,
        required=True,
        metavar=("LABELS_ZIP", "PROBE_DIR"),
        help="Labels zip and M3.4 probe directory (repeatable).",
    )
    ko.add_argument(
        "--dictionary",
        required=True,
        metavar="PATH",
        help="Korean pronunciation lexicon read via korean_data.read_lex.",
    )
    args = p.parse_args(argv)
    summary = (
        build_english(args.corpus, args.output_dir, args.per_speaker)
        if args.cmd == "english"
        else build_korean(args.output_dir, args.group, args.dictionary)
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
