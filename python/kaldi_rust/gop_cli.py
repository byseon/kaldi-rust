# SPDX-License-Identifier: Apache-2.0
# Port of Kaldi src/bin/compute-gop.cc (e02e35f).
# Copyright 2019 Junbo Zhang; 2024 Jiun-Ting Li (National Taiwan Normal University).
"""Compute Goodness of Pronunciation (GOP) and phone-level pronunciation features."""
from contextlib import ExitStack, closing
import sys

from . import _native
from .align_cli import _lookup_table
from .cli import _input, _specifier
from .feature_cli import _object_table_writer, _objects
from .feature_tools_cli import _args, _parser
from .phone_cli import _archive_vectors, _vector
from .posterior_cli import encode as _encode_posterior
from .vector_tools_cli import _encode_float


_INT32_MAX = 0x7FFFFFFF


def _parse_int32(token: str, *, allow_zero: bool, label: str) -> int:
    if not token or not token.isascii() or not token.isdecimal():
        raise ValueError(f"invalid {label}: {token!r}")
    value = int(token)
    minimum = 0 if allow_zero else 1
    if value < minimum or value > _INT32_MAX:
        raise ValueError(f"{label} out of range: {value}")
    return value


def _read_phone_map(rxfilename: str) -> dict[int, int]:
    """Read a two-column Kaldi phone map (old-phone-id new-phone-id)."""
    mapping: dict[int, int] = {}
    with _input(rxfilename) as stream:
        for line_no, raw_line in enumerate(stream, 1):
            line = raw_line.decode("utf-8").rstrip("\r\n")
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"invalid phone map line {line_no}: expected 2 columns, got {len(parts)}"
                )
            old_phone = _parse_int32(parts[0], allow_zero=False, label="old phone ID")
            new_phone = _parse_int32(parts[1], allow_zero=False, label="new phone ID")
            if old_phone in mapping:
                raise ValueError(
                    f"duplicate phone map entry for phone {old_phone} on line {line_no}"
                )
            mapping[old_phone] = new_phone
    if not mapping:
        raise ValueError("phone map is empty")
    return mapping


def _parse_skip_phones(spec: str) -> list[int]:
    if not spec:
        return []
    seen: set[int] = set()
    phones: list[int] = []
    for token in spec.split(":"):
        phone = _parse_int32(token, allow_zero=True, label="skip phone ID")
        if phone not in seen:
            seen.add(phone)
            phones.append(phone)
    return phones


def _load_model(rxfilename: str) -> _native.TransitionModel:
    with _input(rxfilename) as stream:
        data = stream.read()
    if not data.startswith(b"\0B"):
        data = _native.copy_transition_model(data, True)
    return _native.TransitionModel(data)


def _iter_int_vectors(spec: str):
    name, _ = _specifier(spec, "ark", {"s", "cs", "p", "o", "t", "b"})
    with _input(name) as stream:
        yield from _archive_vectors(stream, _vector)


def _alignment_lookup(spec: str):
    return _lookup_table(spec, _iter_int_vectors, _vector)


def _parse_args():
    parser = _parser("compute-gop")
    parser.add_argument(
        "--log-applied",
        choices=("true", "false"),
        default="true",
        help="If true, assume the input probabilities have been applied log.",
    )
    parser.add_argument(
        "--phone-map",
        default="",
        help=(
            "File name containing old->new phone mapping "
            "(each line is: old-integer-id new-integer-id)"
        ),
    )
    parser.add_argument(
        "--skip-phones-string",
        "--skip_phones_string",
        "--skip-phones_string",
        dest="skip_phones_string",
        default="0",
        help="Do not write features and gops for those phones",
    )
    parser.add_argument("model")
    parser.add_argument("transition_alignments")
    parser.add_argument("phoneme_alignments")
    parser.add_argument("probs")
    parser.add_argument("gop")
    parser.add_argument("features")
    return _args(parser, "log-applied")


def _run() -> int:
    args = _parse_args()
    skip_phones = _parse_skip_phones(args.skip_phones_string)
    model = _load_model(args.model)
    phone_map = _read_phone_map(args.phone_map) if args.phone_map else None
    computer = _native._GopComputer(
        model,
        phone_map,
        skip_phones,
        args.log_applied == "true",
    )

    done = 0
    with ExitStack() as stack:
        get_phones = stack.enter_context(_alignment_lookup(args.phoneme_alignments))
        get_tids = stack.enter_context(_alignment_lookup(args.transition_alignments))
        probs = stack.enter_context(closing(_objects(args.probs)))
        write_gop = stack.enter_context(_object_table_writer(args.gop, _encode_posterior))
        write_feat = stack.enter_context(_object_table_writer(args.features, _encode_float))

        for key, matrix_bytes in probs:
            phones = get_phones(key)
            if phones is None:
                print(f"No phoneme alignment for utterance {key}", file=sys.stderr)
                continue
            tids = get_tids(key)
            if tids is None:
                print(f"No transition alignment for utterance {key}", file=sys.stderr)
                continue
            rows = _native._decode_feature_matrix(matrix_bytes)
            if len(phones) != len(rows):
                print(
                    f"The frame numbers of alignment and prob are not equal for {key}",
                    file=sys.stderr,
                )
            posterior_gop, phone_feats = computer.compute(
                rows, phones, model.phone_lengths(tids)
            )
            for example_id, feat in enumerate(phone_feats):
                write_feat(f"{key}.{example_id}", _native._FloatVector(feat))
            write_gop(key, posterior_gop)
            done += 1

    print(f"Processed {done} prob matrices.", file=sys.stderr)
    return 0 if done else 1


def compute_gop() -> int:
    try:
        return _run()
    except (ValueError, OSError, OverflowError, RuntimeError) as exc:
        print(f"compute-gop: {exc}", file=sys.stderr)
        return 1
