"""Kaldi raw and compact lattice archives and frame posteriors."""
import argparse
import struct
from contextlib import ExitStack

from . import _native
from .align_cli import _writer
from .feature_cli import _read_exact
from .phone_cli import _iter_table
from .posterior_cli import encode as encode_posterior


def _weight(token):
    graph, acoustic, *alignment = token.split(",")
    ids = [int(v) for v in alignment[0].split("_") if v] if alignment else []
    return float(graph), float(acoustic), ids


def _read_text(stream):
    states = []
    compact = True
    start = None
    for line in stream:
        fields = line.decode().split()
        if not fields:
            break
        s = int(fields[0])
        if start is None:
            start = s
        high = max(s, int(fields[1])) if len(fields) > 2 else s
        while len(states) <= high:
            states.append([None, []])
        if len(fields) <= 2:
            states[s][0] = _weight(fields[1]) if len(fields) == 2 else (0., 0., [])
        else:
            dest, label = int(fields[1]), int(fields[2])
            if len(fields) > 3 and "," not in fields[3]:
                compact = False
                word = int(fields[3])
                g, a, _ = _weight(fields[4]) if len(fields) > 4 else (0., 0., [])
                ids = [label] if label else []
            else:
                word = label
                g, a, ids = _weight(fields[3]) if len(fields) > 3 else (0., 0., [])
            states[s][1].append((dest, word, g, a, ids))
    return _native.KaldiLattice.from_parts(start, [(f, arcs) for f, arcs in states], compact)


def _read_lattice(stream):
    first = _read_exact(stream, 1)
    if first.isspace():
        return _read_text(stream)
    buf = bytearray(first)
    def read(n):
        data = _read_exact(stream, n)
        buf.extend(data)
        return data
    if first + read(3) != bytes.fromhex("d6fdb27e"):
        raise ValueError("invalid OpenFst magic in lattice archive")
    if read(struct.unpack("<I", read(4))[0]) != b"vector":
        raise ValueError("expected a vector lattice")
    tag = read(struct.unpack("<I", read(4))[0])
    if tag not in (b"lattice4", b"compactlattice44"):
        raise ValueError("unsupported lattice type")
    version, flags, _, _, num_states, _ = struct.unpack("<iiQqqq", read(40))
    if version != 2 or flags or num_states < 0:
        raise ValueError("unsupported lattice header")
    for _ in range(num_states):
        if tag == b"lattice4":
            count, = struct.unpack_from("<q", read(16), 8)
            if count < 0:
                raise ValueError("negative lattice arc count")
            read(20*count)
        else:
            n, = struct.unpack_from("<I", read(12), 8)
            read(n*4)
            count, = struct.unpack("<q", read(8))
            if count < 0:
                raise ValueError("negative compact lattice arc count")
            for _ in range(count):
                n, = struct.unpack_from("<I", read(20), 16)
                read(4*n+4)
    return _native.KaldiLattice.read(bytes(buf))


def iter_lattices(spec):
    return _iter_table(spec, _read_lattice)


def encode_lattice(lat, text):
    if not text:
        return lat.bytes()
    start, states = lat.parts()
    def weight(g, a, ids):
        extra = "," + "_".join(map(str, ids)) if lat.compact else ""
        return f"{g:.9g},{a:.9g}{extra}"
    lines = []
    order = [start] + [s for s in range(len(states)) if s != start]
    for s in order:
        final, arcs = states[s]
        for dest, word, g, a, ids in arcs:
            labels = [word] if lat.compact else [ids[0] if ids else 0, word]
            lines.append("\t".join(map(str, [s, dest, *labels, weight(g, a, ids)])))
        if final is not None:
            lines.append(f"{s}\t{weight(*final)}")
    return ("\n" + "\n".join(lines) + "\n\n").encode()


def lattice_to_post():
    p = argparse.ArgumentParser(prog="lattice-to-post", allow_abbrev=False)
    p.add_argument("--acoustic-scale", type=float, default=1.)
    p.add_argument("--lm-scale", type=float, default=1.)
    p.add_argument("lattices")
    p.add_argument("posteriors")
    p.add_argument("loglikes", nargs="?")
    args = p.parse_args()
    done = 0
    with ExitStack() as stack:
        write, text = stack.enter_context(_writer(args.posteriors))
        scores = stack.enter_context(_writer(args.loglikes)) if args.loglikes else None
        for key, lattice in iter_lattices(args.lattices):
            post, likelihood = lattice.forward_backward(args.acoustic_scale, args.lm_scale)
            write(key, encode_posterior(post, text))
            if scores:
                emit, score_text = scores
                emit(key, (f"{likelihood:.7g}\n".encode() if score_text
                           else b"\0B" + struct.pack("<Bf", 4, likelihood)))
            done += 1
    return 0 if done else 1


def _determinize(lattice, beam, acwt, delta, max_mem, ratio=0.9, attempts=20, unpruned=False,
                 phone_decoder=None):
    import sys
    if attempts < 1 or not 0 < ratio <= 1:
        raise ValueError("determinization requires positive attempts and a beam ratio in (0, 1]")
    max_mem = max(0, max_mem)
    for attempt in range(attempts):
        try:
            source = lattice.pruned(beam, acwt) if attempt else lattice
            if phone_decoder is not None:
                return source.phone_determinize(phone_decoder, beam, acwt, delta, max_mem)
            effective_beam = sys.float_info.max if unpruned and not attempt else beam
            return source.determinize(effective_beam, acwt, delta, max_mem)
        except ValueError as error:
            if str(error) != "lattice determinization exceeded the memory limit" or attempt+1 == attempts:
                raise
            beam *= ratio
            print(f"Retrying lattice determinization with beam {beam:.4g}", file=sys.stderr)


def _lattice_determinize(pruned):
    name = "lattice-determinize-pruned" if pruned else "lattice-determinize"
    p = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    if not pruned:
        p.add_argument("--prune", choices=("true", "false"), default="false")
        p.add_argument("--beam-ratio", type=float, default=0.9)
        p.add_argument("--num-loops", type=int, default=20)
    p.add_argument("--acoustic-scale", type=float, default=1.0)
    p.add_argument("--beam", type=float, default=10.0)
    p.add_argument("--delta", type=float, default=0.0009765625)
    p.add_argument("--max-mem", type=int, default=50_000_000)
    p.add_argument("input")
    p.add_argument("output")
    args = p.parse_args()
    done = 0
    with _writer(args.output) as (write, text):
        for key, lattice in iter_lattices(args.input):
            det = _determinize(lattice, args.beam, args.acoustic_scale, args.delta, args.max_mem,
                               getattr(args, "beam_ratio", 0.9), getattr(args, "num_loops", 20),
                               unpruned=not pruned)
            if not pruned and args.prune == "true":
                det = det.pruned(args.beam, args.acoustic_scale)
            write(key, encode_lattice(det, text))
            done += 1
    return 0 if done else 1


def lattice_determinize_pruned():
    return _lattice_determinize(True)


def lattice_determinize():
    return _lattice_determinize(False)


def gmm_rescore_lattice():
    from .align_cli import _features
    from .training_cli import _read

    p = argparse.ArgumentParser(prog="gmm-rescore-lattice", allow_abbrev=False)
    p.add_argument("--old-acoustic-scale", type=float, default=0.)
    p.add_argument("model")
    p.add_argument("lattices")
    p.add_argument("features")
    p.add_argument("output")
    args = p.parse_args()
    model = _native._AlignmentModel(_read(args.model), 0, 0)
    done = 0
    with _features(args.features) as get, _writer(args.output) as (write, text):
        for key, lattice in iter_lattices(args.lattices):
            feature = get(key)
            if feature is not None:
                write(key, encode_lattice(lattice.compacted().rescore(model, feature, args.old_acoustic_scale), text))
                done += 1
    return 0 if done else 1


def _latgen_options(p, allow_partial):
    p.add_argument("--beam", type=float, default=16.)
    p.add_argument("--min-active", type=int, default=200)
    p.add_argument("--max-active", type=int, default=2**31-1)
    p.add_argument("--lattice-beam", type=float, default=10.)
    p.add_argument("--beam-delta", type=float, default=0.5)
    p.add_argument("--prune-interval", type=int, default=25)
    p.add_argument("--acoustic-scale", type=float, default=0.1)
    p.add_argument("--max-mem", type=int, default=50_000_000)
    p.add_argument("--delta", type=float, default=0.0009765625)
    p.add_argument("--determinize-lattice", choices=("true", "false"), default="true")
    p.add_argument("--phone-determinize", choices=("true", "false"), default="true")
    p.add_argument("--word-determinize", choices=("true", "false"), default="true")
    p.add_argument("--allow-partial", choices=("true", "false"), default=allow_partial)
    p.add_argument("--word-symbol-table")


def _determinize_output(lattice, decoder, args):
    if args.determinize_lattice == "true":
        if args.phone_determinize == "true":
            lattice = _determinize(lattice, args.lattice_beam, args.acoustic_scale,
                                   args.delta, args.max_mem, phone_decoder=decoder)
        if args.word_determinize == "true":
            lattice = _determinize(lattice, args.lattice_beam, args.acoustic_scale,
                                   args.delta, args.max_mem)
        elif args.phone_determinize == "false":
            lattice = lattice.compacted()
    return lattice


def _latgen_inputs(graph, features, model):
    from .align_cli import _features, _graph
    from .feature_cli import _objects
    from .training_cli import _read

    kind, colon, _ = graph.partition(":")
    if colon and kind.split(",")[0] in {"ark", "scp"}:
        decoder = None
        with _features(features) as get:
            for key, fst in _objects(graph, _graph):
                matrix = get(key)
                if matrix is None:
                    import sys
                    print(f"No features for graph {key}", file=sys.stderr)
                    continue
                if decoder is None:
                    decoder = _native._GmmDecoder(model, fst)
                else:
                    decoder.set_graph(fst)
                yield key, matrix, decoder
    else:
        decoder = _native._GmmDecoder(model, _read(graph))
        for key, matrix in _objects(features):
            yield key, matrix, decoder


def gmm_latgen_faster():
    import sys

    from .phone_cli import _encode
    from .training_cli import _read

    p = argparse.ArgumentParser(prog="gmm-latgen-faster", allow_abbrev=False)
    _latgen_options(p, allow_partial="true")
    p.add_argument("model")
    p.add_argument("graph")
    p.add_argument("features")
    p.add_argument("output")
    p.add_argument("words", nargs="?")
    p.add_argument("alignments", nargs="?")
    args = p.parse_args()
    model = _read(args.model)
    symbols = {}
    if args.word_symbol_table:
        for line in _read(args.word_symbol_table).decode().splitlines():
            token, number = line.rsplit(None, 1)
            symbols[int(number)] = token
    done = 0
    with ExitStack() as stack:
        emit, text = stack.enter_context(_writer(args.output))
        words = stack.enter_context(_writer(args.words)) if args.words else None
        alignments = stack.enter_context(_writer(args.alignments)) if args.alignments else None
        for key, obj, decoder in _latgen_inputs(args.graph, args.features, model):
            result = decoder.raw_lattice(obj, args.acoustic_scale, args.beam, args.min_active,
                                         args.max_active, args.beam_delta, args.lattice_beam,
                                         args.allow_partial == "true", args.prune_interval)
            if result is None:
                print(f"No lattice for {key}", file=sys.stderr)
                continue
            lattice, final = result
            if not final:
                print(f"Partial traceback for {key}", file=sys.stderr)
            if words or alignments or symbols:
                w, a = lattice.best_path(args.acoustic_scale)
                for dest, values in ((words, w), (alignments, a)):
                    if dest:
                        dest[0](key, _encode([(i,) for i in values], dest[1]))
                if symbols:
                    print(key, *(symbols[n] for n in w), file=sys.stderr)
            lattice = _determinize_output(lattice, decoder, args)
            emit(key, encode_lattice(lattice, text))
            done += 1
    return 0 if done else 1
