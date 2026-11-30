import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import _native
from test_fst_cli import vector, states


INF = math.inf


class DeterminizeStarTest(unittest.TestCase):
    def test_epsilon_chain_and_delayed_final_output(self):
        graph = vector([(INF, [(0, 7, 0.5, 1)]), (INF, [(3, 8, 1.0, 2)]), (2.0, [])])
        result = states(_native.fst_determinize_star(bytes(graph), False, 1/1024, -1))
        self.assertEqual(result, [(INF, [(3, 7, 1.5, 2)]), (2.0, []), (INF, [(0, 8, 0.0, 1)])])
        final_chain = vector([(INF, [(0, 9, 1.0, 1)]), (0.5, [])])
        self.assertEqual(states(_native.fst_determinize_star(bytes(final_chain), False, 1/1024, -1)),
                         [(INF, [(0, 9, 1.5, 1)]), (0.0, [])])
        large = 2**30 + 4
        graph = vector([(INF, [(0, large, 0., 1)]), (INF, [(1, large, 0., 2)]), (0., [])])
        expected = [(INF, [(1, large, 0., 2)]), (0., []), (INF, [(0, large, 0., 1)])]
        self.assertEqual(states(_native.fst_determinize_star(bytes(graph), True, 1/1024, -1)), expected)

    def test_multiple_paths_and_bounded_epsilon_cycle(self):
        parallel = bytes(vector([(INF, [(1, 4, 0.5, 1), (1, 4, 1.0, 1)]), (0.0, [])]))
        for log, expected in ((False, 0.5), (True, -math.log(math.exp(-0.5) + math.exp(-1.0)))):
            arcs = states(_native.fst_determinize_star(parallel, log, 1/1024, -1))
            self.assertAlmostEqual(arcs[0][1][0][2], expected, places=6)
        loop = bytes(vector([(INF, [(0, 0, math.log(2), 0), (2, 4, 0.0, 1)]), (0.0, [])]))
        arcs = states(_native.fst_determinize_star(loop, True, 1/1024, -1))
        self.assertAlmostEqual(arcs[0][1][0][2], -1.09812379, places=6)
        with self.assertRaisesRegex(ValueError, 'max-states'):
            _native.fst_determinize_star(loop, True, 1/1024, 2)
        with self.assertRaisesRegex(ValueError, 'max-states'):
            _native.fst_determinize_star(parallel, True, 1/1024, 1)

    def test_nonfunctional_fst_and_empty(self):
        graph = bytes(vector([(INF, [(1, 1, 0.0, 1), (1, 2, 0.0, 2)]), (0.0, []), (0.0, [])]))
        with self.assertRaisesRegex(ValueError, 'not functional'):
            _native.fst_determinize_star(graph, False, 1/1024, -1)
        self.assertFalse(states(_native.fst_determinize_star(bytes(vector([])), True, 1/1024, -1)))

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires native Kaldi tools")
    def test_native_subsequential_and_table_cli(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"])
        graph = bytes(vector([(INF, [(0, 2, .5, 1), (5, 2, 1.0, 2)]),
                              (INF, [(5, 3, 1.0, 3)]), (INF, [(4, 3, .5, 4)]),
                              (INF, [(4, 0, .2, 4)]), (.1, [(3, 0, .5, 4)])]))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for log in ("false", "true"):
                ref = subprocess.run([native/"fstdeterminizestar", f"--use-log={log}"], input=graph,
                                     capture_output=True, check=True).stdout
                cmd = [sys.executable, "-c", "from kaldi_rust.determinize_cli import fstdeterminizestar; fstdeterminizestar()",
                       f"--use-log={log}"]
                ours = subprocess.run(cmd, input=graph, capture_output=True, check=True).stdout
                (root/"ours").write_bytes(ours)
                (root/"ref").write_bytes(ref)
                subprocess.run([native/"fstequal", root/"ours", root/"ref"], check=True)
                out = subprocess.run(cmd + ["ark:-", "ark:-"], input=b"utt " + graph,
                                     capture_output=True, check=True)
                self.assertEqual(out.stdout, b"utt " + ours)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires trained mini LibriSpeech and native Kaldi")
    def test_real_lexicon_and_thirty_dev_transcripts(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        lang = s5 / "data/lang"
        words = dict((word, int(idx)) for word, idx in
                     (line.split() for line in (lang/"words.txt").read_text().splitlines()))
        oov = int((lang/"oov.int").read_text())
        trie, final_states, grammar = {}, set(), []
        for line in (s5/"data/dev_clean_2/text").read_text().splitlines()[:30]:
            state = 0
            for word in line.split()[1:]:
                label = words.get(word, oov)
                if (state, label) not in trie:
                    dest = len(trie) + 1
                    trie[state, label] = dest
                    grammar.append(f"{state} {dest} {label} {label}")
                state = trie[state, label]
            final_states.add(state)
        grammar.extend(str(state) for state in sorted(final_states))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = ("\n".join(grammar) + "\n").encode()
            (root/"G").write_bytes(subprocess.run([native/"fstcompile"], input=data, capture_output=True,
                                                  check=True).stdout)
            subprocess.run([native/"fsttablecompose", lang/"L_disambig.fst", root/"G", root/"LG"], check=True)
            graph = (root/"LG").read_bytes()
            for log in ("false", "true"):
                subprocess.run([native/"fstdeterminizestar", f"--use-log={log}", root/"LG", root/"ref"], check=True)
                ours = _native.fst_determinize_star(graph, log == "true", 1/1024, -1)
                (root/"ours").write_bytes(ours)
                subprocess.run([native/"fstequal", root/"ref", root/"ours"], check=True)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires native OpenFst")
    def test_symbol_tables_in_ark_and_scp(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            syms = root/"syms"
            syms.write_text("<eps> 0\nphone 8\nword 323\n")
            graph = subprocess.run([native/"fstcompile", f"--isymbols={syms}", f"--osymbols={syms}",
                                    "--keep_isymbols=true", "--keep_osymbols=true"],
                                   input=b"0 1 phone word\n1\n", capture_output=True, check=True).stdout
            command = [sys.executable, "-c", "from kaldi_rust.determinize_cli import fstdeterminizestar; fstdeterminizestar()"]
            ark, scp = root/"graphs.ark", root/"graphs.scp"
            subprocess.run(command + ["ark:-", f"ark,scp:{ark},{scp}"], input=b"one "+graph+b"two "+graph, check=True)
            second = subprocess.run(command + [f"scp:{scp}", "ark:-"], capture_output=True, check=True)
            self.assertEqual(second.stdout, ark.read_bytes())
            obj = _native.fst_determinize_star(graph, False, 1/1024, -1)
            self.assertEqual(second.stdout, b"one "+obj+b"two "+obj)
            (root/"out.fst").write_bytes(obj)
            printed = subprocess.run([native/"fstprint", root/"out.fst"], capture_output=True, check=True)
            self.assertIn(b"phone\tword", printed.stdout)
