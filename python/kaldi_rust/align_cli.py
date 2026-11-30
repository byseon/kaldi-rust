"""Align features with binary Kaldi GMM-HMMs and compiled transcript graphs."""
import argparse
from contextlib import closing, contextmanager, ExitStack
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile

from . import _native
from .cli import _input, _records, _specifier
from .feature_cli import _archive_writer, _Locations, _object, _objects, _output, _read_exact


_VECTOR_TAG = bytes.fromhex("d6fdb27e06000000") + b"vector\x08\0\0\0standard"


def _graph(stream):
    header = _read_exact(stream, len(_VECTOR_TAG) + 40)
    if not header.startswith(_VECTOR_TAG):
        raise ValueError("expected a binary vector FST with standard arcs")
    version, flags, _, start, states, _ = struct.unpack("<iiQqqq", header[len(_VECTOR_TAG):])
    if version != 2 or flags & ~3 or states < 0 or start < -1 or start >= states:
        raise ValueError("expected an unaligned version-2 standard vector FST")
    buffer = bytearray(header)
    # Standard vector FSTs can carry one symbol table for each label side.
    # Skip their typed fields to find the end of the archive entry, and keep
    # the original bytes so graph transforms can round-trip sparse symbol IDs.
    def take(count):
        if count < 0:
            raise ValueError("negative field length in FST symbol table")
        value = _read_exact(stream, count)
        buffer.extend(value)
        return value

    def string():
        take(struct.unpack("<i", take(4))[0])

    for bit in (1, 2):
        if flags & bit:
            if struct.unpack("<i", take(4))[0] != 2125658996:
                raise ValueError("invalid FST symbol table")
            string()
            _, size = struct.unpack("<qq", take(16))
            if size < 0:
                raise ValueError("negative FST symbol count")
            for _ in range(size):
                string()
                take(8)
    for _ in range(states):
        state = _read_exact(stream, 12)
        num_arcs = struct.unpack_from("<q", state, 4)[0]
        if num_arcs < 0:
            raise ValueError("negative arc count in vector FST")
        buffer.extend(state)
        buffer.extend(_read_exact(stream, num_arcs * 16))
    return bytes(buffer)


def _graphs(spec):
    name, _ = _specifier(spec, "ark", {"s", "cs", "p", "o", "t", "b"})
    with _input(name) as stream:
        while True:
            char = stream.read(1)
            while char and char.isspace():
                char = stream.read(1)
            if not char:
                return
            key = bytearray()
            while char and not char.isspace():
                key.extend(char)
                char = stream.read(1)
            yield key.decode(), _graph(stream)


@contextmanager
def _lookup_table(spec, sequential, read_object):
    if spec.partition(":")[0].split(",")[0] == "scp":
        source, _ = _specifier(spec, "scp", {"s", "cs", "p", "o", "t", "b"})
        with _input(source) as stream:
            index = dict(_records(stream))
        with closing(_Locations(read_object)) as locations:
            yield lambda key: locations.get(index[key]) if key in index else None
        return

    _, flags = _specifier(spec, "ark", {"s", "cs", "p", "o", "t", "b"})
    with closing(sequential(spec)) as items:
        if {"s", "cs"}.issubset(flags):
            current = next(items, None)
            def get(key):
                nonlocal current
                while current is not None and current[0] < key:
                    current = next(items, None)
                return current[1] if current is not None and current[0] == key else None
        else:
            buffered = {}
            def get(key):
                if key not in buffered:
                    for utt, obj in items:
                        buffered[utt] = obj
                        if utt == key:
                            break
                return buffered.get(key)
        yield get


def _features(spec):
    return _lookup_table(spec, _objects, _object)


@contextmanager
def _writer(spec):
    dest, flags = _specifier(spec, "ark", {"scp", "t"})
    with _archive_writer(("ark,scp:" if "scp" in flags else "ark:") + dest) as emit:
        yield emit, "t" in flags


def _align(argv, *, mapped=False):
    parser = argparse.ArgumentParser(prog="align-compiled-mapped" if mapped else "gmm-align-compiled",
                                     allow_abbrev=False)
    parser.add_argument("--transition-scale", type=float, default=1.)
    parser.add_argument("--self-loop-scale", type=float, default=1.)
    parser.add_argument("--acoustic-scale", type=float, default=1.)
    parser.add_argument("--beam", type=float, default=200.)
    parser.add_argument("--retry-beam", type=float, default=0.)
    parser.add_argument("--careful", choices=("true", "false"), default="false")
    parser.add_argument("--binary", choices=("true", "false"), default="true",
                        help="table output format is selected by the wspecifier, as in Kaldi")
    parser.add_argument("model")
    parser.add_argument("graphs")
    parser.add_argument("features")
    parser.add_argument("alignments")
    parser.add_argument("scores", nargs="?")
    args = parser.parse_args(["--careful=true" if a == "--careful" else a for a in argv])
    with _input(args.model) as stream:
        aligner = _native._MappedAligner if mapped else _native._AlignmentModel
        data = stream.read()
        if mapped and not data.startswith(b"\0B"):
            data = _native.copy_transition_model(data, True)
        model = aligner(data, args.transition_scale, args.self_loop_scale)
    done = failed = 0
    with ExitStack() as stack:
        if mapped:
            get = stack.enter_context(_lookup_table(args.graphs, _graphs, _graph))
            items = ((key, get(key), feature) for key, feature in _objects(args.features))
        else:
            get = stack.enter_context(_features(args.features))
            items = ((key, graph, get(key)) for key, graph in _graphs(args.graphs))
        write_ali, text = stack.enter_context(_writer(args.alignments))
        if args.scores:
            write_score, score_text = stack.enter_context(_writer(args.scores))
        for key, graph, feature in items:
            result = None if feature is None or graph is None else model.align(
                graph, feature, args.acoustic_scale, args.beam, args.retry_beam, args.careful == "true")
            if result is None:
                print(f"No alignment for {key}", file=sys.stderr)
                failed += 1
                continue
            path, score = result
            if text:
                write_ali(key, (" ".join(map(str, path)) + "\n").encode())
            else:
                obj = bytearray(b"\0B" + struct.pack("<Bi", 4, len(path)))
                for tid in path:
                    obj.extend(struct.pack("<Bi", 4, tid))
                write_ali(key, obj)
            if args.scores:
                write_score(key, (f"{score:.7g}\n".encode() if score_text
                                  else b"\0B" + struct.pack("<Bf", 4, score)))
            done += 1
    print(f"Done {done}, errors on {failed}", file=sys.stderr)
    if not done:
        raise ValueError("no utterances aligned")


def gmm_align_compiled():
    try:
        _align(sys.argv[1:])
    except (OSError, ValueError, OverflowError) as exc:
        sys.exit(f"gmm-align-compiled: {exc}")


def align_compiled_mapped():
    try:
        _align(sys.argv[1:], mapped=True)
    except (OSError, ValueError, OverflowError) as exc:
        sys.exit(f"align-compiled-mapped: {exc}")


def _boost(argv):
    parser = argparse.ArgumentParser(prog="gmm-boost-silence", allow_abbrev=False)
    parser.add_argument("--boost", type=float, default=1.5)
    parser.add_argument("phones", help="colon-separated silence phone IDs")
    parser.add_argument("model")
    parser.add_argument("output")
    args = parser.parse_args(argv)
    if not math.isfinite(args.boost) or args.boost <= 0:
        raise ValueError("boost must be positive and finite")
    with tempfile.TemporaryDirectory() as folder:
        template = Path(folder) / "input.mdl"
        output = Path(folder) / "output.mdl"
        with _input(args.model) as stream:
            data = stream.read()
        template.write_bytes(data)
        phones = {int(p) for p in args.phones.split(":")} if args.phones else set()
        model = _native._AlignmentModel(data, 1, 1)
        selected = model.phone_pdfs(phones)
        pdfs = _native.read_gmm_pdfs(template)
        for index in selected:
            pdf = pdfs[index]
            pdfs[index] = _native.DiagGmm([w*args.boost for w in pdf.weights], pdf.means, pdf.variances)
        _native.write_gmm_pdfs(template, output, pdfs)
        with output.open("rb") as src, _output(args.output) as dst:
            shutil.copyfileobj(src, dst)


def gmm_boost_silence():
    try:
        _boost(sys.argv[1:])
    except (OSError, ValueError, OverflowError) as exc:
        sys.exit(f"gmm-boost-silence: {exc}")


def align_equal_compiled():
    from .phone_cli import _encode
    p = argparse.ArgumentParser(prog="align-equal-compiled", allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("graphs")
    p.add_argument("features")
    p.add_argument("output")
    args = p.parse_args()
    done = 0
    with _features(args.features) as get, _writer(args.output) as (write, text):
        for key, graph in _graphs(args.graphs):
            data = get(key)
            ids = None if data is None else _native.equal_alignment(key, graph, data)
            if ids is None:
                print(f"No equal alignment for {key}", file=sys.stderr)
                continue
            write(key, _encode([(id_,) for id_ in ids], text))
            done += 1
    return 0 if done else 1
