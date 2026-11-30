"""Check the weighted input/output relation without running a reference ASR."""
from collections import defaultdict
import math
import os
from pathlib import Path
import subprocess
import random
import unittest

from kaldi_rust import _native
from test_fst_cli import states, vector


def relation(graph, log):
    """Enumerate every successful path in a small acyclic transducer."""
    paths = defaultdict(list)
    def visit(state, inputs, outputs, cost):
        final, arcs = graph[state]
        if math.isfinite(final):
            paths[inputs, outputs].append(cost + final)
        for i, o, weight, dest in arcs:
            visit(dest, inputs + ((i,) if i else ()), outputs + ((o,) if o else ()), cost + weight)
    visit(0, (), (), 0.)
    return {pair: -math.log(math.fsum(math.exp(-v) for v in values)) if log else min(values)
            for pair, values in paths.items()}


def new_graph(seed):
    rng = random.Random(seed)
    labels = rng.sample(range(1, 2**18), 3)
    emitted = {i: rng.randrange(1, 2**18) for i in labels}
    emitted[0] = 0
    n = rng.randrange(4, 9)
    graph = []
    for state in range(n-1):
        arcs = []
        for dest in [state+1] + [rng.randrange(state+1,n) for _ in range(rng.randrange(4))]:
            label = rng.choice([0, *labels])
            weight = rng.randrange(32) / 16
            arcs.append((label, emitted[label], weight, dest))
        rng.shuffle(arcs)
        graph.append((rng.choice([math.inf, math.inf, 0., .5]), arcs))
    return graph + [(0., [])]


def maximum_residual(graph, log, delta):
    source = bytes(vector(graph))
    expected = relation(states(source), log)
    actual = relation(states(_native.fst_determinize_star(source, log, delta, -1)), log)
    if actual.keys() != expected.keys():
        raise AssertionError("accepted input/output sequences differ")
    return max(abs(actual[k] - expected[k]) for k in expected)


class DeterminizeSemantics(unittest.TestCase):
    def test_generated_dags_against_path_enumeration(self):
        # The log test records an upstream behavior visible with reconverging
        # epsilons. The independent native comparison below tests the port.
        log_differences = 0
        for seed in range(256):
            graph = new_graph(seed)
            with self.subTest(seed=seed):
                self.assertLess(maximum_residual(graph, False, 0.), 3e-6)
                log_differences += maximum_residual(graph, True, 0.) >= 3e-6
        self.assertEqual(log_differences, 24)

    def test_ambiguous_subset_matches_under_default_delta(self):
        delta = 1/1024
        for seed in range(64):
            rng = random.Random(seed+1024)
            # The middle residual matches both outer candidates. The outers
            # differ by 1.5 delta. Use distinct suffixes to observe both costs.
            labels = rng.sample(range(1, 2**18), 5)
            arcs = []
            for label, offset in zip(labels, (0, 1.5*delta, .75*delta)):
                arcs.extend([(label, label, 0., 1), (label, label, 1.+offset, 2)])
            rng.shuffle(arcs)
            graph = [(math.inf,arcs), (math.inf,[(labels[3],0,0.,3)]),
                     (math.inf,[(labels[4],0,0.,3)]), (0.,[])]
            for log in (False, True):
                with self.subTest(seed=seed, log=log):
                    self.assertLessEqual(maximum_residual(graph, log, delta), delta + 1e-6)
                    self.assertLess(maximum_residual(graph, log, 0.), 3e-6)

    def test_reconverging_epsilon_paths_have_two_contributions(self):
        # Two paths emit the same word. After taking the word arc, epsilon
        # transitions join them before the final state. Unit weights give
        # total probability 2. The pinned native builder counts one path twice.
        graph = [(math.inf, [(1, 9, 0., 1), (1, 9, 0., 2)]),
                 (math.inf, [(0, 0, 0., 2)]), (math.inf, [(0, 0, 0., 3)]), (0., [])]
        raw = bytes(vector(graph))
        key = ((1,), (9,))
        self.assertAlmostEqual(relation(graph, True)[key], -math.log(2), places=6)
        got = _native.fst_determinize_star(raw, True, 0., -1)
        self.assertAlmostEqual(relation(states(got), True)[key], -math.log(3), places=6)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires an independent Kaldi build")
    def test_matches_native_kaldi_on_new_graphs(self):
        binary = Path(os.environ["KALDI_RUST_NATIVE_BIN"]) / "fstdeterminizestar"
        for seed in range(256):
            source = bytes(vector(new_graph(seed)))
            for log in (False, True):
                with self.subTest(seed=seed, log=log):
                    native = subprocess.check_output(
                        [binary, f"--use-log={str(log).lower()}", "--delta=0", "-", "-"],
                        input=source, stderr=subprocess.DEVNULL)
                    rust = _native.fst_determinize_star(source, log, 0., -1)
                    a, b = relation(states(native), log), relation(states(rust), log)
                    self.assertEqual(a.keys(), b.keys())
                    self.assertLess(max(abs(v-b[k]) for k,v in a.items()), 3e-6)
