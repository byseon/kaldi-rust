"""Find a minimum-edit word transcript in each Kaldi lattice."""
import argparse
from contextlib import ExitStack
import math
import struct
import sys

from . import _native
from .align_cli import _writer
from .cli import _input
from .lattice_cli import encode_lattice, iter_lattices
from .lattice_scoring_cli import _vector
from .phone_cli import iter_alignments


def _wer(counts, words, *, overall=False):
    errors = sum(counts)
    percent = 100. * errors / words if words else (math.inf if errors else math.nan)
    ins, dels, subs = counts
    label = "Overall %WER" if overall else "%WER"
    print(f"{label} {percent:.6g} [ {errors} / {words}, {ins} insertions, "
          f"{dels} deletions, {subs} {'substitutions' if overall else 'sub'} ]", file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(prog="lattice-oracle", description=__doc__, allow_abbrev=False)
    p.add_argument("--word-symbol-table")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--wildcard-symbols", default="", help="colon-separated word IDs ignored in scoring")
    group.add_argument("--wildcard-symbols-list", help="filename with one word symbol per line")
    p.add_argument("--write-lattices", help="write weighted oracle paths for acyclic input lattices")
    p.add_argument("lattices")
    p.add_argument("references")
    p.add_argument("transcriptions")
    p.add_argument("edit_distances", nargs="?")
    a = p.parse_args(argv)
    symbols = None
    if a.word_symbol_table:
        with _input(a.word_symbol_table) as f:
            symbols = {int(i): word for word, i in (line.decode().split() for line in f)}
    if a.wildcard_symbols_list:
        if symbols is None:
            p.error("--wildcard-symbols-list requires --word-symbol-table")
        by_name = {word: i for i, word in symbols.items()}
        with _input(a.wildcard_symbols_list) as f:
            wild = {by_name[line.decode().strip()] for line in f}
    else:
        wild = set(map(int, a.wildcard_symbols.split(":"))) if a.wildcard_symbols else set()
    refs = dict(iter_alignments(a.references))
    total = [0, 0, 0]
    words = done = failed = 0
    with ExitStack() as stack:
        def writer(spec):
            return stack.enter_context(_writer(spec)) if spec else None
        transcript, distances, paths = map(writer, (a.transcriptions, a.edit_distances, a.write_lattices))
        for key, lattice in iter_lattices(a.lattices):
            print(f"Lattice {key} read.", file=sys.stderr)
            if key not in refs:
                print(f"No reference present for utterance {key}", file=sys.stderr)
                failed += 1
                continue
            result = _native.lattice_oracle(lattice, refs[key], wild, paths is not None)
            done += 1
            if result is None:
                print(f"Best-path failed for key {key}", file=sys.stderr)
                failed += 1
                continue
            oracle, counts, path = result
            reference = [w for w in refs[key] if w and w not in wild]
            _wer(counts, len(reference))
            print(f"For utterance {key}, best cost {sum(counts)}", file=sys.stderr)
            words += len(reference)
            total = [cum + n for cum, n in zip(total, counts)]
            if transcript:
                _vector(transcript, key, oracle)
            if distances:
                emit, text = distances
                value = sum(counts)
                emit(key, f"{value} \n".encode() if text else b"\0B" + struct.pack("<Bi", 4, value))
            if paths:
                emit, text = paths
                emit(key, encode_lattice(path, text))
            if symbols is not None:
                for label, ids in [("oracle", oracle), ("reference", reference)]:
                    print(f"{key} ({label})", *(symbols[i] for i in ids), file=sys.stderr)
    _wer(total, words, overall=True)
    print(f"Scored {done} lattices, {failed} not present in ref.", file=sys.stderr)
    return 0
