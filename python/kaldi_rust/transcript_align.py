"""Align reference and ASR hypothesis transcripts from a JSONL manifest."""

import argparse
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple
import unicodedata

from .codeswitch import alignment_session
from .mfa_runtime import use_cli_runtime
from .g2p import LANG, build_g2p_config, parse_g2p_engines
from .multilingual_align import (
    model_paths,
    resolve_resources,
    tagged_words,
    write_result,
)

ROLES = ("reference", "hypothesis")


class RoleInput(NamedTuple):
    text: str
    source: str
    words: list


class Record(NamedTuple):
    utterance_id: str
    audio: Path
    output: Path
    roles: dict[str, RoleInput]


def _validate_utterance_id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("utterance_id must be a nonempty string")
    if (
        value in (".", "..")
        or "/" in value
        or "\\" in value
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
        or Path(value).name != value
    ):
        raise ValueError(f"unsafe utterance_id {value!r}")
    return value


def _id_key(utterance_id):
    return unicodedata.normalize(
        "NFC", unicodedata.normalize("NFC", utterance_id).casefold()
    )


def _parse_role(raw, role, default_lang):
    if not isinstance(raw, dict):
        raise ValueError(f"{role} must be an object with text and source")
    if set(raw) != {"text", "source"}:
        raise ValueError(f"{role} requires exactly text and source")
    text, source = raw.get("text"), raw.get("source")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{role}.text must be a nonempty string")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{role}.source must be a nonempty string")
    words = tagged_words(text, default_lang)
    return RoleInput(text, source, words)


def _path_keys(path):
    path = Path(path)
    resolved = path.resolve()
    keys = (
        (resolved.parent, _id_key(resolved.name)),
        (path.parent.resolve(), _id_key(path.name)),
    )
    try:
        st = path.stat()
        return keys, (st.st_dev, st.st_ino)
    except OSError:
        return keys, None


def _reject_input_output_aliases(inputs, outputs):
    input_paths, input_inodes = set(), set()
    for path in dict.fromkeys(Path(p) for p in inputs):
        keys, inode = _path_keys(path)
        input_paths.update(keys)
        if inode is not None:
            input_inodes.add(inode)
    for out in outputs:
        if out.is_dir():
            raise ValueError(f"output path is a directory: {out}")
        keys, inode = _path_keys(out)
        if any(k in input_paths for k in keys) or (
            inode is not None and inode in input_inodes
        ):
            raise ValueError(f"output path aliases an input path: {out}")


def read_manifest(manifest, output_dir, default_lang=None, *, extra_inputs=()):
    manifest, output_dir = Path(manifest), Path(output_dir)
    if (output_dir.exists() or output_dir.is_symlink()) and not output_dir.is_dir():
        raise ValueError(f"output directory is not a directory: {output_dir}")
    records, seen_ids = [], {}
    with manifest.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("manifest row must be a JSON object")
                if unknown := row.keys() - {"utterance_id", "audio", "language", *ROLES}:
                    raise ValueError(f"unknown transcript manifest fields: {sorted(unknown)}")
                uid = _validate_utterance_id(row.get("utterance_id"))
                key = _id_key(uid)
                if key in seen_ids:
                    raise ValueError(
                        f"duplicate or colliding utterance_id {uid!r} (conflicts with {seen_ids[key]!r})"
                    )
                raw_audio = row.get("audio")
                if not isinstance(raw_audio, str) or not raw_audio.strip():
                    raise ValueError("audio must be a nonempty string")
                audio = (manifest.parent / raw_audio).resolve()
                if audio.is_dir():
                    raise ValueError(f"audio path is a directory: {audio}")
                record_lang = row["language"] if "language" in row else default_lang
                if "language" in row and (
                    not isinstance(record_lang, str)
                    or not re.fullmatch(LANG, record_lang)
                ):
                    raise ValueError(f"invalid language {record_lang!r}")
                roles = {
                    role: _parse_role(row[role], role, record_lang)
                    for role in ROLES
                    if role in row
                }
                if not roles:
                    raise ValueError("record must include reference and/or hypothesis")
                seen_ids[key] = uid
                records.append(Record(uid, audio, output_dir / f"{uid}.json", roles))
            except (OSError, ValueError) as exc:
                raise ValueError(f"{manifest}:{number}: {exc}") from exc
    if not records:
        raise ValueError(f"{manifest}: empty manifest")
    _reject_input_output_aliases(
        [manifest, *(r.audio for r in records), *extra_inputs],
        [r.output for r in records],
    )
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, metavar="MANIFEST.jsonl")
    parser.add_argument("output_dir", type=Path, metavar="OUTPUT_DIR")
    parser.add_argument("--model", action="append", default=[], metavar="LANG=PATH")
    parser.add_argument(
        "--dict", dest="dictionaries", action="append", default=[], metavar="LANG=PATH"
    )
    parser.add_argument(
        "--g2p-engine", action="append", default=[], metavar="ENGINE|LANG=ENGINE[,...]"
    )
    args = parser.parse_args(argv)
    try:
        models = model_paths(args.model)
        dictionaries = model_paths(args.dictionaries)
        default_engine, engine_overrides = parse_g2p_engines(args.g2p_engine)
        g2p_config = build_g2p_config(
            g2p_engine=default_engine, g2p_engines=engine_overrides
        )
        default_lang = next(iter(models)) if len(models) == 1 else None
        cli_inputs = (*models.values(), *dictionaries.values())
        records = read_manifest(
            args.manifest, args.output_dir, default_lang, extra_inputs=cli_inputs
        )
        use_cli_runtime(
            "kaldi_rust.transcript_align", sys.argv[1:] if argv is None else argv
        )
        vocabulary = [
            dict(w) for r in records for e in r.roles.values() for w in e.words
        ]
        resolved_models, resolved_dicts = resolve_resources(
            vocabulary, models, dictionaries, g2p_config=g2p_config
        )
        extra = [
            p
            for p in (*resolved_models.values(), *resolved_dicts.values())
            if Path(p) not in cli_inputs
        ]
        if extra:
            _reject_input_output_aliases(extra, [r.output for r in records])
        with alignment_session(
            vocabulary,
            resolved_models,
            resolved_dicts,
            g2p_engine=g2p_config.for_tags(resolved_models.keys()),
        ) as align:
            for record in records:
                alignments = {}
                try:
                    for role, entry in record.roles.items():
                        result = align(
                            record.audio,
                            [dict(w) for w in entry.words],
                            score_candidates=False,
                        )
                        alignments[role] = {
                            **result,
                            "text": entry.text,
                            "source": entry.source,
                        }
                    write_result(
                        {
                            "utterance_id": record.utterance_id,
                            "audio": str(record.audio),
                            "alignments": alignments,
                        },
                        record.output,
                    )
                except (OSError, ValueError, ImportError, RuntimeError) as exc:
                    raise ValueError(
                        f"{record.utterance_id} ({record.audio}): {exc}"
                    ) from exc
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
