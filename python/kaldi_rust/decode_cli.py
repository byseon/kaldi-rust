"""Decode binary feature tables with a GMM-HMM and a fixed HCLG."""
import argparse
from contextlib import ExitStack
import sys

from . import _native
from .align_cli import _writer
from .cli import _input
from .feature_cli import _objects
from .phone_cli import _encode


def _decode(argv):
    parser = argparse.ArgumentParser(prog="gmm-decode-faster", allow_abbrev=False)
    parser.add_argument("--acoustic-scale", type=float, default=0.1)
    parser.add_argument("--beam", type=float, default=16.0)
    parser.add_argument("--max-active", type=int, default=2**31-1)
    parser.add_argument("--min-active", type=int, default=20)
    parser.add_argument("--beam-delta", type=float, default=0.5)
    parser.add_argument("--hash-ratio", type=float, default=2.0)
    parser.add_argument("--allow-partial", choices=("true", "false"), default="true")
    parser.add_argument("--word-symbol-table")
    parser.add_argument("model")
    parser.add_argument("graph")
    parser.add_argument("features")
    parser.add_argument("words")
    parser.add_argument("alignments", nargs="?")
    args = parser.parse_args(argv)
    with _input(args.model) as m, _input(args.graph) as g:
        decoder = _native._GmmDecoder(m.read(), g.read())
    symbols = {}
    if args.word_symbol_table:
        with _input(args.word_symbol_table) as stream:
            for line in stream:
                word, idx = line.decode().split()
                symbols[int(idx)] = word
    done = failed = 0
    with ExitStack() as stack:
        emit_words, text = stack.enter_context(_writer(args.words))
        if args.alignments:
            emit_align, align_text = stack.enter_context(_writer(args.alignments))
        for key, obj in _objects(args.features):
            result = decoder.decode(obj, args.acoustic_scale, args.beam, args.min_active,
                                    args.max_active, args.beam_delta, args.allow_partial == "true",
                                    args.hash_ratio)
            if result is None:
                failed += 1
                continue
            words, alignment, final = result
            if not final:
                print(f"Partial traceback for {key}", file=sys.stderr)
            emit_words(key, _encode([(w,) for w in words], text))
            if args.alignments:
                emit_align(key, _encode([(v,) for v in alignment], align_text))
            if args.word_symbol_table:
                print(key, *(symbols[w] for w in words), file=sys.stderr)
            done += 1
    print(f"Done {done} utterances, failed for {failed}", file=sys.stderr)
    if not done:
        raise ValueError("no utterances decoded")


def gmm_decode_faster():
    try:
        _decode(sys.argv[1:])
    except (OSError, ValueError, OverflowError, KeyError) as exc:
        sys.exit(f"gmm-decode-faster: {exc}")
