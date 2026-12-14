#!/usr/bin/env python3
"""Blind pronunciation error scorer using WAV, target text, and fixed MFA resources."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from kaldi_rust.codeswitch import _dictionary, alignment_session
from kaldi_rust.g2p import LANG, build_g2p_config, parse_g2p_engines
from kaldi_rust.multilingual_align import model_paths, resolve_resources, tagged_words

PROMPT_KEYS = frozenset({"utterance_id", "audio", "text", "language"})
SCORE_METHOD_TARGET_NLL = "target-nll"
SCORE_METHOD_BEST_ALT_MARGIN = "best-alternative-margin"
SCORE_METHODS = (SCORE_METHOD_TARGET_NLL, SCORE_METHOD_BEST_ALT_MARGIN)
_POS_RE = re.compile(r"_[BIES]$")
_ARPA_STRESS_RE = re.compile(r"^([A-Z]{2,})[012]$")
_DEFAULT_NON_SPEECH_PHONES = frozenset({"sil", "spn", "nsn", "<eps>"})
_META_NON_SPEECH_SCALAR_KEYS = (
    "optional_silence_phone",
    "oov_phone",
    "other_noise_phone",
    "silence_phone",
    "laughter_phone",
    "bracketed_phone",
)
_META_NON_SPEECH_LIST_KEYS = ("silence_phones", "non_speech_phones")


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


def _is_english_tag(lang: str) -> bool:
    primary = re.split(r"[-_]", lang.strip().lower(), maxsplit=1)[0]
    return primary in {"en", "eng", "english"}


def _phone_group_key(phone: str, lang: str) -> str:
    base = _POS_RE.sub("", phone)
    if _is_english_tag(lang) and (match := _ARPA_STRESS_RE.match(base)):
        return match.group(1)
    return base


def _read_mfa_phones(model_path: Path) -> list[str]:
    model_path = Path(model_path)
    try:
        with zipfile.ZipFile(model_path) as zf:
            names = zf.namelist()
            if "meta.json" in names:
                member = "meta.json"
            else:
                matches = [
                    name
                    for name in names
                    if not name.endswith("/")
                    and not name.startswith("__MACOSX/")
                    and PurePosixPath(name).name == "meta.json"
                ]
                if len(matches) != 1:
                    raise ValueError(f"{model_path}: missing unique meta.json")
                member = matches[0]
            raw = zf.read(member).decode("utf-8-sig")
    except (OSError, zipfile.BadZipFile, KeyError, UnicodeDecodeError) as exc:
        raise ValueError(f"{model_path}: invalid MFA zip meta.json: {exc}") from exc
    try:
        meta = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{model_path}: invalid meta.json: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"{model_path}: meta.json must be a JSON object")
    raw_phones = meta.get("phones")
    if not isinstance(raw_phones, list) or not raw_phones:
        raise ValueError(f"{model_path}: meta.json missing non-empty phones list")
    non_speech = set(_DEFAULT_NON_SPEECH_PHONES)
    for key in _META_NON_SPEECH_SCALAR_KEYS:
        val = meta.get(key)
        if isinstance(val, str) and val:
            non_speech.add(val)
    for key in _META_NON_SPEECH_LIST_KEYS:
        vals = meta.get(key)
        if isinstance(vals, list):
            non_speech.update(v for v in vals if isinstance(v, str) and v)
    phones: set[str] = set()
    for phone in raw_phones:
        if (
            not isinstance(phone, str)
            or not phone
            or any(ch.isspace() for ch in phone)
            or "\x00" in phone
            or _POS_RE.search(phone)
        ):
            raise ValueError(
                f"{model_path}: invalid phone symbol {phone!r} in meta.json"
            )
        if (
            phone in non_speech
            or phone.startswith("#")
            or (phone.startswith("<") and phone.endswith(">"))
        ):
            continue
        phones.add(phone)
    if not phones:
        raise ValueError(f"{model_path}: meta.json contains no speech phones")
    return sorted(phones)


def _build_phone_alternatives(phones: list[str], lang: str) -> dict[str, list[str]]:
    unique_phones = sorted(set(phones))
    keys = {phone: _phone_group_key(phone, lang) for phone in unique_phones}
    return {
        target: [alt for alt in unique_phones if keys[alt] != keys[target]]
        for target in unique_phones
    }


def _build_tokens(
    raw_words: list[dict],
    first_prons: dict[str, dict[str, str]],
    engines: dict[str, str],
    phone_alternatives: dict[str, dict[str, list[str]]] | None = None,
) -> list[dict]:
    tokens: list[dict] = []
    for item in raw_words:
        word, lang = item["word"], item["lang"]
        lex = first_prons.get(lang, {})
        if (pron := lex.get(word) or lex.get(word.lower())) is not None:
            token: dict = {"word": word, "lang": lang, "pronunciations": [pron]}
        elif lang in engines:
            token = {"word": word, "lang": lang}
        else:
            raise ValueError("oov")
        if phone_alternatives is not None:
            token["phone_alternatives"] = phone_alternatives[lang]
        tokens.append(token)
    return tokens


def _single_phone_scores(phone_info: dict):
    for candidate in phone_info.get("candidates") or ():
        names = candidate["phones"]
        score = candidate.get("forward_log_score")
        if (len(names) == 1 and isinstance(score, (int, float))
                and not isinstance(score, bool) and math.isfinite(score)):
            yield _POS_RE.sub("", names[0]), score


def _phone_error_score(phone_info: dict) -> float | None:
    frames = phone_info.get("frame_count")
    if type(frames) is not int or frames <= 0:
        return None
    target = _POS_RE.sub("", phone_info["phone"])
    return next((-score / frames for name, score in _single_phone_scores(phone_info)
                 if name == target), None)


def _phone_margin_score(phone_info: dict, lang: str) -> dict:
    """Compare exact-length forward scores on the selected phone's frame interval."""
    result = {"target_nll": None, "best_alternative_phone": None, "error_score": None}
    frames = phone_info.get("frame_count")
    if type(frames) is not int or frames <= 0:
        return result
    target = _POS_RE.sub("", phone_info["phone"])
    scores = dict(_single_phone_scores(phone_info))
    if target not in scores:
        return result
    result["target_nll"] = -scores[target] / frames
    target_group = _phone_group_key(target, lang)
    # Inventory order is lexical. An exact score tie retains the first symbol.
    competitors = (name for name in scores if _phone_group_key(name, lang) != target_group)
    best = max(competitors, key=scores.__getitem__, default=None)
    if best is not None:
        margin = (scores[best] - scores[target]) / frames
        if math.isfinite(margin):
            result.update(error_score=margin, best_alternative_phone=best)
    return result


def _extract_words(
    result: dict,
    *,
    score_method: str = SCORE_METHOD_TARGET_NLL,
    default_lang: str | None = None,
) -> list[dict]:
    aligned = result.get("words") if isinstance(result, dict) else None
    if not isinstance(aligned, list) or not aligned:
        raise ValueError("empty_alignment")
    out = []
    for w in aligned:
        if not isinstance(w, dict) or "word" not in w:
            raise ValueError("alignment_error")
        word_lang = str(w["lang"]) if w.get("lang") is not None else default_lang
        if score_method == SCORE_METHOD_BEST_ALT_MARGIN:
            phones = [
                {"phone": str(p["phone"]), **_phone_margin_score(p, word_lang or "")}
                for p in (w.get("phones") or ())
            ]
        else:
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
    score_method: str = SCORE_METHOD_TARGET_NLL,
) -> dict:
    """Score utterances blindly with session reuse by active language set."""
    if score_method not in SCORE_METHODS:
        raise ValueError(f"unsupported score_method: {score_method!r}")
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
    phone_alternatives: dict[str, dict[str, list[str]]] | None = None
    if score_method == SCORE_METHOD_BEST_ALT_MARGIN:
        zip_phones: dict[Path, list[str]] = {}
        phone_alternatives = {}
        for lang in sorted({w["lang"] for w in all_words}):
            model_path = res_models[lang]
            resolved = Path(model_path).resolve()
            if resolved not in zip_phones:
                zip_phones[resolved] = _read_mfa_phones(model_path)
            phone_alternatives[lang] = _build_phone_alternatives(
                zip_phones[resolved], lang
            )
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
            tokens = _build_tokens(
                row["raw_words"], first_prons, engines, phone_alternatives
            )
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
                        ),
                        score_method=score_method,
                        default_lang=row["language"],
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
    parser.add_argument(
        "--score-method",
        choices=SCORE_METHODS,
        default=SCORE_METHOD_TARGET_NLL,
    )
    args = parser.parse_args(argv)
    try:
        summary = score_prompts(
            args.prompts,
            args.output,
            model_paths(args.model),
            model_paths(args.dictionaries),
            parse_explicit_g2p_engines(args.g2p_engines),
            score_method=args.score_method,
        )
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
