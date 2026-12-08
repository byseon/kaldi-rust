#!/usr/bin/env python3
"""Blind pronunciation error scorer using WAV, target text, and fixed MFA resources."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from kaldi_rust.codeswitch import _dictionary, alignment_session
from kaldi_rust.g2p import LANG, build_g2p_config, parse_g2p_engines
from kaldi_rust.multilingual_align import model_paths, resolve_resources, tagged_words

PROMPT_KEYS = frozenset({"utterance_id", "audio", "text", "language"})
_POS_RE = re.compile(r"_[BIES]$")


def read_prompts(path: Path) -> list[dict]:
    """Read and strictly validate blind JSONL rows with exact required keys."""

    def _no_dups(pairs):
        if len(pairs) != len(obj := dict(pairs)):
            raise ValueError("duplicate JSON key")
        return obj

    path, rows, seen = Path(path), [], set()
    with path.open(encoding="utf-8-sig") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_no_dups)
                if not isinstance(row, dict) or set(row) != PROMPT_KEYS:
                    raise ValueError(f"expected exact keys {sorted(PROMPT_KEYS)}")
                if any(
                    not isinstance(row[k], str) or not row[k].strip()
                    for k in PROMPT_KEYS
                ):
                    raise ValueError("all fields must be nonempty strings")
                uid, audio, lang = row["utterance_id"], row["audio"], row["language"]
                if uid in seen or "\x00" in audio or not re.fullmatch(LANG, lang):
                    raise ValueError(
                        f"duplicate utterance_id {uid!r}"
                        if uid in seen
                        else "invalid audio path or language tag"
                    )
                seen.add(uid)
                rows.append(
                    {
                        "utterance_id": uid,
                        "audio": path.parent / audio,
                        "language": lang,
                        "raw_words": tagged_words(row["text"], lang),
                    }
                )
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: empty prompts file")
    return rows


def _check_engines(engines: dict[str, str]):
    cfg = build_g2p_config(g2p_engines=engines)
    if bad := [
        f"{lang}={eng}" for lang, eng in engines.items() if not cfg.is_external(lang)
    ]:
        raise ValueError(f"--g2p-engine requires external engine(s): {', '.join(bad)}")
    return cfg


def parse_explicit_g2p_engines(bindings: list[str]) -> dict[str, str]:
    if any("=" not in item for binding in bindings for item in binding.split(",")):
        raise ValueError("expected LANG=ENGINE for --g2p-engine")
    _, engines = parse_g2p_engines(bindings)
    _check_engines(engines)
    return engines


def _load_first_prons(dict_path: Path, words: set[str]) -> dict[str, str]:
    entries = _dictionary(dict_path, {word.lower() for word in words})
    return {word: " ".join(next(iter(variants))) for word, variants in entries.items()}


def _build_tokens(
    raw_words: list[dict],
    first_prons: dict[str, dict[str, str]],
    engines: dict[str, str],
) -> list[dict]:
    tokens: list[dict] = []
    for item in raw_words:
        word, lang = item["word"], item["lang"]
        lex = first_prons.get(lang, {})
        if (pron := lex.get(word) or lex.get(word.lower())) is not None:
            tokens.append({"word": word, "lang": lang, "pronunciations": [pron]})
        elif lang in engines:
            tokens.append({"word": word, "lang": lang})
        else:
            raise ValueError("oov")
    return tokens


def _phone_error_score(phone_info: dict) -> float | None:
    target = _POS_RE.sub("", phone_info["phone"])
    frames = phone_info.get("frame_count")
    if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
        return None
    for candidate in phone_info.get("candidates", []):
        names = candidate["phones"]
        if len(names) == 1 and _POS_RE.sub("", names[0]) == target:
            score = candidate.get("forward_log_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
                return -score / frames
    return None


def _extract_words(result: dict) -> list[dict]:
    aligned = result.get("words") if isinstance(result, dict) else None
    if not isinstance(aligned, list) or not aligned:
        raise ValueError("empty_alignment")
    out = []
    for w in aligned:
        if not isinstance(w, dict) or "word" not in w:
            raise ValueError("alignment_error")
        phones = [
            {"phone": str(p["phone"]), "error_score": _phone_error_score(p)}
            for p in (w.get("phones") or ())
        ]
        out.append(
            {
                "word": str(w["word"]),
                "phones": phones,
                **({"lang": str(w["lang"])} if w.get("lang") is not None else {}),
            }
        )
    if not any(w["phones"] for w in out):
        raise ValueError("empty_alignment")
    return out


def _classify_error(exc: Exception) -> str:
    if isinstance(exc, OSError):
        return "missing_audio" if isinstance(exc, FileNotFoundError) else "audio_error"
    if isinstance(exc, ValueError) and str(exc) in {"oov", "empty_alignment"}:
        return str(exc)
    return (
        "alignment_error"
        if isinstance(exc, (RuntimeError, ValueError, KeyError, TypeError))
        else type(exc).__name__
    )


def score_prompts(
    prompts_path: Path,
    output_path: Path,
    models: dict[str, Path],
    dictionaries: dict[str, Path],
    g2p_engines: dict[str, str] | None = None,
) -> dict:
    """Score utterances blindly with session reuse by active language set."""
    prompts_path, output_path, engines = (
        Path(prompts_path),
        Path(output_path),
        dict(g2p_engines or {}),
    )
    g2p_cfg = _check_engines(engines)
    rows = read_prompts(prompts_path)
    protected = {
        prompts_path.resolve(),
        *(r["audio"].resolve() for r in rows),
        *(Path(p).resolve() for p in (*models.values(), *dictionaries.values())),
    }
    if (
        output_path.exists() and output_path.is_dir()
    ) or output_path.resolve() in protected:
        raise ValueError(f"refusing to overwrite protected path: {output_path}")
    all_words = [w for r in rows for w in r["raw_words"]]
    res_models, res_dicts = resolve_resources(all_words, models, dictionaries)
    g2p_cfg.validate_for_tags(res_models.keys(), allowed_tags=models.keys())
    if output_path.resolve() in {
        p.resolve() for p in (*res_models.values(), *res_dicts.values())
    }:
        raise ValueError(f"refusing to overwrite protected path: {output_path}")
    first_prons = {
        lang: _load_first_prons(dp, {w["word"] for w in all_words if w["lang"] == lang})
        for lang, dp in res_dicts.items()
    }
    records, groups, failures = [{} for _ in rows], {}, Counter()

    def _fail(row: dict, exc: Exception) -> dict:
        reason = _classify_error(exc)
        failures[reason] += 1
        return {
            "utterance_id": row["utterance_id"],
            "language": row["language"],
            "words": [],
            "error": reason,
        }

    for idx, row in enumerate(rows):
        try:
            tokens = _build_tokens(row["raw_words"], first_prons, engines)
            groups.setdefault(tuple(sorted({t["lang"] for t in tokens})), []).append(
                (idx, row, tokens)
            )
        except Exception as exc:
            records[idx] = _fail(row, exc)
    for lang_key, items in groups.items():
        vocab = list(
            {
                (t["lang"], t["word"], tuple(t.get("pronunciations", ()))): dict(t)
                for _, _, ts in items
                for t in ts
            }.values()
        )
        with alignment_session(
            vocab,
            {k: res_models[k] for k in lang_key},
            {k: res_dicts[k] for k in lang_key},
            generate_oovs=None,
            g2p_engines={k: engines[k] for k in lang_key if k in engines},
        ) as align:
            for idx, row, tokens in items:
                try:
                    if not row["audio"].is_file():
                        raise FileNotFoundError(str(row["audio"]))
                    words_out = _extract_words(
                        align(
                            str(row["audio"].resolve()), tokens, score_candidates=True
                        )
                    )
                    records[idx] = {
                        "utterance_id": row["utterance_id"],
                        "language": row["language"],
                        "words": words_out,
                        "error": None,
                    }
                except Exception as exc:
                    records[idx] = _fail(row, exc)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        for r in records
    )
    with tempfile.TemporaryDirectory(dir=output_path.parent) as tmp_dir:
        (staged := Path(tmp_dir) / output_path.name).write_text(body, encoding="utf-8")
        staged.replace(output_path)
    return {
        "total": len(records),
        "succeeded": len(records) - (f := sum(failures.values())),
        "failed": f,
        "failure_reasons": dict(sorted(failures.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", action="append", default=[], metavar="LANG=PATH")
    parser.add_argument(
        "--dict", dest="dictionaries", action="append", default=[], metavar="LANG=PATH"
    )
    parser.add_argument(
        "--g2p-engine",
        dest="g2p_engines",
        action="append",
        default=[],
        metavar="LANG=ENGINE",
    )
    args = parser.parse_args(argv)
    try:
        summary = score_prompts(
            args.prompts,
            args.output,
            model_paths(args.model),
            model_paths(args.dictionaries),
            parse_explicit_g2p_engines(args.g2p_engines),
        )
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
