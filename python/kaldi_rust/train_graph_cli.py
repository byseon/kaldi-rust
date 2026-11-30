"""Compile transition-ID training graphs for integer transcripts."""
import argparse
import sys

from . import _native
from .cli import _input
from .feature_cli import _archive_writer
from .phone_cli import iter_alignments


def _compile(argv):
    parser = argparse.ArgumentParser(prog="compile-train-graphs", allow_abbrev=False)
    parser.add_argument("--transition-scale", type=float, default=0.)
    parser.add_argument("--self-loop-scale", type=float, default=0.)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--read-disambig-syms")
    parser.add_argument("--reorder", choices=("true", "false"), default="true")
    parser.add_argument("--rm-eps", choices=("true", "false"), default="false")
    parser.add_argument("tree")
    parser.add_argument("model")
    parser.add_argument("lexicon")
    parser.add_argument("transcripts")
    parser.add_argument("graphs")
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    def contents(name):
        with _input(name) as stream:
            return stream.read()
    symbols = ([int(x) for x in contents(args.read_disambig_syms).split()]
               if args.read_disambig_syms else [])
    compiler = _native._TrainingGraphCompiler(contents(args.tree), contents(args.model),
        contents(args.lexicon), symbols, (args.transition_scale, args.self_loop_scale), args.rm_eps == "true")
    done = failed = 0
    with _archive_writer(args.graphs) as write:
        for key, words in iter_alignments(args.transcripts):
            graph = compiler.compile(words, args.reorder == "true")
            if graph is None:
                print(f"Empty decoding graph for utterance {key}", file=sys.stderr)
                failed += 1
            else:
                write(key, graph)
                done += 1
    print(f"Succeeded for {done} graphs, failed for {failed}", file=sys.stderr)
    return 0 if done else 1


def compile_train_graphs():
    try:
        sys.exit(_compile(sys.argv[1:]))
    except (ValueError, OSError, OverflowError) as exc:
        sys.exit(f"compile-train-graphs: {exc}")
