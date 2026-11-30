"""Kaldi phone-clustering and context-dependency questions."""
import argparse
import sys

from . import _native
from .cli import _input
from .feature_cli import _output


def _sets(name):
    with _input(name) as stream:
        return [[int(i) for i in line.split()] for line in stream]


def _compile(argv):
    p = argparse.ArgumentParser(prog="compile-questions", allow_abbrev=False)
    p.add_argument("--context-width", type=int, default=3)
    p.add_argument("--central-position", type=int, default=1)
    p.add_argument("--num-iters-refine", type=int, default=0)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("topology")
    p.add_argument("questions")
    p.add_argument("output")
    a = p.parse_args(argv)
    with _input(a.topology) as stream:
        topo = stream.read()
    result = _native.compile_questions(topo, _sets(a.questions), a.context_width,
                                      a.central_position, a.num_iters_refine, a.binary == "true")
    with _output(a.output) as stream:
        stream.write(result)


def compile_questions():
    try:
        _compile(sys.argv[1:])
    except (ValueError, OSError, OverflowError) as exc:
        sys.exit(f"compile-questions: {exc}")


def _cluster(argv):
    p = argparse.ArgumentParser(prog="cluster-phones", allow_abbrev=False)
    p.add_argument("--context-width", type=int, default=3)
    p.add_argument("--central-position", type=int, default=1)
    p.add_argument("--pdf-class-list", default="1")
    p.add_argument("--mode", choices=("questions", "k-means"), default="questions")
    p.add_argument("--num-classes", type=int, default=-1)
    p.add_argument("stats")
    p.add_argument("phone_sets")
    p.add_argument("output")
    a = p.parse_args(argv)
    if a.mode == "questions" and a.num_classes != -1:
        p.error("--num-classes applies to k-means")
    with _input(a.stats) as stream:
        data = stream.read()
    groups = _native.cluster_phones(data, _sets(a.phone_sets),
                                   [int(i) for i in a.pdf_class_list.split(":")],
                                   a.central_position,
                                   a.num_classes if a.mode == "k-means" else None)
    with _output(a.output) as stream:
        for group in groups:
            stream.write((" ".join(map(str, group)) + "\n").encode())


def cluster_phones():
    try:
        _cluster(sys.argv[1:])
    except (ValueError, OSError, OverflowError) as exc:
        sys.exit(f"cluster-phones: {exc}")


def _build(argv):
    p = argparse.ArgumentParser(prog="build-tree", allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("--context-width", type=int, default=3)
    p.add_argument("--central-position", type=int, default=1)
    p.add_argument("--max-leaves", type=int, default=0)
    p.add_argument("--thresh", type=float, default=300.)
    p.add_argument("--cluster-thresh", type=float, default=-1.)
    p.add_argument("--round-num-leaves", choices=("true", "false"), default="true")
    p.add_argument("--verbose", type=int, default=0)
    p.add_argument("stats")
    p.add_argument("roots")
    p.add_argument("questions")
    p.add_argument("topology")
    p.add_argument("tree")
    a = p.parse_args(argv)
    with _input(a.roots) as stream:
        roots = []
        for line in stream:
            share, split, *phones = line.split()
            if share not in (b"shared", b"not-shared") or split not in (b"split", b"not-split"):
                raise ValueError("invalid roots sharing or splitting flag")
            roots.append((share == b"shared", split == b"split", [int(p) for p in phones]))
    def contents(name):
        with _input(name) as stream:
            return stream.read()
    tree, count = _native.build_tree(contents(a.stats), roots, contents(a.questions),
                                    contents(a.topology),
                                    (a.context_width, a.central_position),
                                    (a.max_leaves, a.thresh, a.cluster_thresh,
                                     a.round_num_leaves == "true", a.binary == "true"))
    with _output(a.tree) as stream:
        stream.write(tree)
    print(f"Wrote context tree with {count} pdfs", file=sys.stderr)


def build_tree():
    try:
        _build(sys.argv[1:])
    except (ValueError, OSError, OverflowError) as exc:
        sys.exit(f"build-tree: {exc}")
