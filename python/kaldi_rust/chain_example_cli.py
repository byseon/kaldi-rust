"""Archive transport for the Rust Kaldi chain-example processing tools."""
import argparse
from contextlib import ExitStack
import secrets
import sys

from . import _native
from .cli import _input
from .feature_cli import _archive_writer, _objects, _read_exact


def _named_table(spec, convert):
    if spec is None:
        return None
    import struct

    def value(stream):
        first = _read_exact(stream, 1)
        if convert is float and first == b"\0":
            if _read_exact(stream, 2) != b"B\x04":
                raise ValueError("invalid binary supervision scale")
            return struct.unpack("<f", _read_exact(stream, 4))[0]
        fields = (first + stream.readline()).decode().split()
        if len(fields) != 1:
            raise ValueError("expected a single table value")
        return convert(fields[0])

    return dict(_objects(spec, value))


def copy_main(argv=None):
    parser = argparse.ArgumentParser(prog="nnet3-chain-copy-egs", allow_abbrev=False)
    parser.add_argument("--random", choices=("true", "false"), default="false")
    parser.add_argument("--keep-proportion", type=float, default=1.)
    parser.add_argument("--srand", type=int, default=0)
    parser.add_argument("--frame-shift", type=int, default=0)
    parser.add_argument("--left-context", type=int, default=-1)
    parser.add_argument("--right-context", type=int, default=-1)
    parser.add_argument("--weights")
    parser.add_argument("--outputs")
    parser.add_argument("source")
    parser.add_argument("dest", nargs="+")
    args = parser.parse_args(argv)
    weights = _named_table(args.weights, float)
    names = _named_table(args.outputs, str)
    with ExitStack() as stack:
        writers = [stack.enter_context(_archive_writer(d)) for d in args.dest]
        read, written = _native._chain_copy_egs(
            _objects(args.source, _native._read_chain_record), writers, args.srand,
            args.random == "true", args.keep_proportion, args.frame_shift,
            args.left_context, args.right_context, weights, names)
    print(f"Read {read} neural-network training examples, wrote {written}", file=sys.stderr)
    return 0 if written else 1


def shuffle_main(argv=None):
    parser = argparse.ArgumentParser(prog="nnet3-chain-shuffle-egs", allow_abbrev=False)
    parser.add_argument("--srand", type=int, default=0)
    parser.add_argument("--buffer-size", type=int, default=0)
    parser.add_argument("source")
    parser.add_argument("dest")
    args = parser.parse_args(argv)
    if args.buffer_size < 0:
        parser.error("buffer-size must be nonnegative")
    # Full shuffle uses a random device in Kaldi. The bounded shuffle uses srand.
    seed = args.srand & 0xffffffff if args.buffer_size else secrets.randbelow(2147483646) + 1
    with _archive_writer(args.dest) as write:
        written = _native._chain_shuffle_egs(
            _objects(args.source, _native._read_chain_record), write, seed, args.buffer_size)
    print(f"Shuffled order of {written} neural-network training examples", file=sys.stderr)
    return 0 if written else 1


def merge_main(argv=None):
    parser = argparse.ArgumentParser(prog="nnet3-chain-merge-egs", allow_abbrev=False)
    parser.add_argument("--compress", choices=("true", "false"), default="false")
    parser.add_argument("--multilingual-eg", choices=("true", "false"), default="false")
    parser.add_argument("--minibatch-size", default="64")
    parser.add_argument("--measure-output-frames", help=argparse.SUPPRESS)
    parser.add_argument("--discard-partial-minibatches", help=argparse.SUPPRESS)
    parser.add_argument("source")
    parser.add_argument("dest")
    args = parser.parse_args(argv)
    with _archive_writer(args.dest) as write:
        written, discarded = _native._chain_merge_egs(
            _objects(args.source, _native._read_chain_record), write, args.minibatch_size,
            args.compress == "true", args.multilingual_eg == "true")
    print(f"Wrote {written} minibatches and discarded {discarded} examples", file=sys.stderr)
    return 0 if written else 1


def get_main(argv=None):
    from functools import partial
    from .align_cli import _lookup_table
    from .feature_cli import _object
    from .vector_tools_cli import _float_vector

    parser = argparse.ArgumentParser(prog="nnet3-chain-get-egs", allow_abbrev=False)
    parser.add_argument("--num-frames", default="1")
    parser.add_argument("--num-frames-overlap", type=int, default=0)
    parser.add_argument("--srand", type=int, default=0)
    parser.add_argument("--frame-subsampling-factor", type=int, default=1)
    parser.add_argument("--left-context", type=int, default=0)
    parser.add_argument("--right-context", type=int, default=0)
    parser.add_argument("--left-context-initial", type=int, default=-1)
    parser.add_argument("--right-context-final", type=int, default=-1)
    parser.add_argument("--compress", choices=("true", "false"), default="true")
    parser.add_argument("--long-key", choices=("true", "false"), default="false")
    parser.add_argument("--online-ivectors", "--ivectors")
    parser.add_argument("--online-ivector-period", type=int, default=1)
    parser.add_argument("--deriv-weights-rspecifier")
    parser.add_argument("--length-tolerance", type=int, default=100)
    parser.add_argument("--supervision-length-tolerance", type=int, default=1)
    parser.add_argument("--normalization-fst-scale", type=float, default=1.)
    parser.add_argument("normalization_fst", nargs="?")
    parser.add_argument("features")
    parser.add_argument("supervision")
    parser.add_argument("dest")
    args = parser.parse_args(argv)
    norm = b""
    if args.normalization_fst:
        with _input(args.normalization_fst) as stream:
            norm = stream.read()
    generator = _native.ChainExampleGenerator(
        args.num_frames, args.frame_subsampling_factor, args.num_frames_overlap, args.srand,
        args.left_context, args.right_context, args.left_context_initial, args.right_context_final,
        args.compress == "true", args.long_key == "true", norm, args.normalization_fst_scale)
    utterances = chunks = input_frames = chunk_frames = skipped = norm_failures = 0
    with ExitStack() as stack:
        def table(spec, reader):
            return stack.enter_context(_lookup_table(spec, partial(_objects, read_object=reader), reader))
        get_sup = table(args.supervision, _native._read_utterance_supervision)
        get_ivectors = table(args.online_ivectors, _object) if args.online_ivectors else None
        get_weights = table(args.deriv_weights_rspecifier, _float_vector) if args.deriv_weights_rspecifier else None
        write = stack.enter_context(_archive_writer(args.dest))
        for key, feature in _objects(args.features):
            sup = get_sup(key)
            ivectors = get_ivectors(key) if get_ivectors else None
            weights = get_weights(key) if get_weights else None
            if sup is None or (get_ivectors and ivectors is None) or (get_weights and weights is None):
                skipped += 1
                continue
            count, length, supervised, failed = generator.generate(
                key, feature, sup, ivectors, args.online_ivector_period, weights.values() if weights else None,
                args.length_tolerance, args.supervision_length_tolerance, write)
            utterances += 1
            skipped += not count
            norm_failures += failed
            chunks += count
            input_frames += length
            chunk_frames += supervised
    print(f"Split {utterances} utts, with total length {input_frames} frames into {chunks} chunks.", file=sys.stderr)
    if norm_failures:
        print(f"Normalization failed for {norm_failures} chunks; wrote their unnormalized supervision.", file=sys.stderr)
    if skipped:
        print(f"Skipped {skipped} utterances.", file=sys.stderr)
    if chunks:
        print(f"Average chunk length was {chunk_frames / chunks:.6f} frames.", file=sys.stderr)
    return 0 if chunks else 1


def acc_lda_main(argv=None):
    from .training_cli import _read, _write
    p = argparse.ArgumentParser(prog="nnet3-chain-acc-lda-stats", allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("--rand-prune", type=float, default=0.)
    p.add_argument("nnet")
    p.add_argument("egs")
    p.add_argument("stats")
    args = p.parse_args(argv)
    stats, count = _native._chain_acc_lda(_objects(args.egs, _native._read_chain_record), _read(args.nnet),
                                         args.rand_prune)
    if not count:
        raise ValueError("accumulated no chain examples")
    _write(args.stats, stats.bytes(args.binary == "true"))
    print(f"Accumulated LDA statistics for {count} chain examples", file=sys.stderr)
    return 0


def transform_main(argv=None):
    import struct
    from .lda_training_cli import _matrix, _merged
    from .training_cli import _write

    p = argparse.ArgumentParser(prog="nnet-get-feature-transform", allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("--dim", type=int, default=-1)
    p.add_argument("--within-class-factor", type=float, default=0.001)
    p.add_argument("--max-singular-value", type=float, default=5.)
    p.add_argument("--remove-offset", choices=("true", "false"), default="true")
    p.add_argument("--write-cholesky")
    p.add_argument("--write-within-covar")
    p.add_argument("output")
    p.add_argument("stats", nargs="+")
    a = p.parse_args(argv)
    binary = a.binary == "true"
    matrix, lower = _merged(a.stats).feature_transform(a.dim, a.remove_offset == "true", a.within_class_factor,
                                                       a.max_singular_value, bool(a.write_cholesky or a.write_within_covar))
    _write(a.output, _matrix(matrix, binary))
    for path, tag in ((a.write_cholesky, b"FT "), (a.write_within_covar, b"FP ")):
        if path:
            values = [row[:i+1] for i, row in enumerate(lower)] if tag == b"FT " else [
                [sum(a*b for a,b in zip(row, lower[j])) for j in range(i+1)] for i,row in enumerate(lower)]
            if binary:
                data = (b"\0B" + tag + struct.pack("<Bi", 4, len(lower)) +
                        b"".join(struct.pack(f"<{len(row)}f", *row) for row in values))
            else:
                data = ("[ " + "\n".join(" ".join(map(str, row)) for row in values) + " ]\n").encode()
            _write(path, data)
    return 0
