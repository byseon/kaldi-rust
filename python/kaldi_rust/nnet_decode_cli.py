"""Generate Kaldi lattices using a CPU TDNN acoustic model and a decoding graph."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import sys

from . import _native
from .align_cli import _features, _graph, _writer
from .feature_cli import _objects
from .lattice_cli import _determinize_output, _latgen_options, encode_lattice
from .nnet_model_cli import _split_am
from .phone_cli import _encode
from .training_cli import _read
from .nnet_forward import score_options, scorer, validate_inputs, with_ivectors


def _ordered_decode(jobs, decode, threads, limit):
    if threads == 1:
        yield from map(decode, jobs)
        return
    pending = deque()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for job in jobs:
            pending.append(pool.submit(decode, job))
            if len(pending) >= limit:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def _load_decode_am(name):
    transitions, body = _split_am(_read(name))
    return transitions, *scorer(body, True)


def _latgen(argv, parallel):
    name = "nnet3-latgen-faster" + ("-parallel" if parallel else "")
    p = argparse.ArgumentParser(prog=name, description=__doc__, allow_abbrev=False)
    _latgen_options(p, allow_partial="false")
    score_options(p)
    p.add_argument("--minimize", choices=("false",), default="false")
    if parallel:
        p.add_argument("--num-threads", type=int, default=1)
        p.add_argument("--num-threads-total", type=int, default=0)
    p.add_argument("model")
    p.add_argument("graph")
    p.add_argument("features")
    p.add_argument("output")
    p.add_argument("words", nargs="?")
    p.add_argument("alignments", nargs="?")
    args = p.parse_args(argv)
    threads = getattr(args, "num_threads", 1)
    limit = getattr(args, "num_threads_total", 0)
    if limit <= 0:
        limit = threads + 20
    if threads < 1 or limit < threads:
        p.error("expected positive num-threads and num-threads-total >= num-threads")
    transitions, model, ivector_dim, score = _load_decode_am(args.model)
    validate_inputs(args, p, ivector_dim)
    symbols = {}
    if args.word_symbol_table:
        for line in _read(args.word_symbol_table).decode().splitlines():
            word, idx = line.rsplit(None, 1)
            symbols[int(idx)] = word

    def make_decoder(graph):
        return _native._MappedLatticeDecoder(transitions, graph, model.num_pdfs)

    fixed = None
    with ExitStack() as stack:
        if args.graph.partition(":")[0].split(",")[0] in ("ark", "scp"):
            get_features = stack.enter_context(_features(args.features))
            jobs = ((key, graph, get_features(key)) for key, graph in _objects(args.graph, _graph))
        else:
            fixed = make_decoder(_read(args.graph))
            jobs = ((key, None, features) for key, features in _objects(args.features))
        emit, text = stack.enter_context(_writer(args.output))
        words = stack.enter_context(_writer(args.words)) if args.words else None
        alignments = stack.enter_context(_writer(args.alignments)) if args.alignments else None

        def decode(job):
            key, graph, features, ivector, online = job
            if features is None:
                return key, None
            decoder = fixed if graph is None else make_decoder(graph)
            scores = score(features, args.frame_subsampling_factor, args.frames_per_chunk,
                           ivector, online, args.online_ivector_period)
            result = decoder.raw_lattice(scores, args.acoustic_scale, args.beam, args.min_active,
                                         args.max_active, args.beam_delta, args.lattice_beam,
                                         args.allow_partial == "true", args.prune_interval)
            if result is None:
                return key, None
            lattice, final = result
            best = lattice.best_path(args.acoustic_scale) if words or alignments or symbols else None
            return key, (_determinize_output(lattice, decoder, args), final, best)

        done = failed = 0
        for key, result in _ordered_decode(with_ivectors(stack, args, jobs), decode, threads, limit):
            if result is None:
                failed += 1
                print(f"No lattice for {key}", file=sys.stderr)
                continue
            lattice, final, best = result
            if not final:
                print(f"Partial traceback for {key}", file=sys.stderr)
            if best is not None:
                for dest, values in zip((words, alignments), best):
                    if dest:
                        dest[0](key, _encode([(i,) for i in values], dest[1]))
                if symbols:
                    print(key, *(symbols[i] for i in best[0]), file=sys.stderr)
            emit(key, encode_lattice(lattice, text))
            done += 1
    print(f"Done {done} utterances, failed for {failed}", file=sys.stderr)
    return 0 if done else 1


def latgen_main(argv=None):
    return _latgen(argv, False)


def parallel_main(argv=None):
    return _latgen(argv, True)
