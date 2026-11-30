import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from kaldi_rust import _native
from kaldi_rust.tree_questions_cli import _build, _cluster, _compile


TOPO = b"""<Topology>
<TopologyEntry> <ForPhones> 1 2 3 </ForPhones>
<State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State>
<State> 1 </State> </TopologyEntry> </Topology>
"""


def tree_stats():
    def integer(x):
        return struct.pack("<Bi", 4, x)
    def size(x):
        return struct.pack("<BI", 252, x)
    data = bytearray(b"\0BBTS " + size(9))
    for left in (1, 2, 3):
        for center in (1, 2, 3):
            data.extend(b"EV " + size(3))
            for k, v in ((-1, 0), (0, left), (1, center)):
                data.extend(integer(k) + integer(v))
            mu = center*10 + left
            data.extend(b"TGCL " + struct.pack("<BdBd", 8, 1000., 8, .01))
            data.extend(b"DM " + integer(2) + integer(1) + struct.pack("<dd", mu*1000., (mu*mu + 1)*1000.))
    return bytes(data)


class TreeQuestionsTest(unittest.TestCase):
    def test_floored_gaussian_splits_clustering_and_formats(self):
        data = tree_stats()
        groups = _native.cluster_phones(data, [[3], [1], [2]], [0], 1, None)
        self.assertTrue(all([x] in groups for x in (1, 2, 3)))
        self.assertEqual(len(groups), 4)
        q = [[1, 2], [1], [2], [3]]
        binary = _native.compile_questions(TOPO, q, 2, 1, 0, True)
        text = _native.compile_questions(TOPO, q, 2, 1, 0, False)
        model, _ = _native.initialize_mono(TOPO.decode(), 1)
        # A topology is a standalone Kaldi object when preceded by its own header.
        raw_topo = b"\0B" + model.split(b"<TransitionModel> ", 1)[1].split(b"</Topology> ", 1)[0] + b"</Topology> "
        self.assertEqual(binary, _native.compile_questions(raw_topo, q+q, 2, 1, 0, True))
        roots = [(True, True, [1, 2, 3])]
        args = ((2, 1), (5, 0., 0., False, True))
        tree, n = _native.build_tree(data, roots, binary, TOPO, *args)
        self.assertEqual(n, 5)
        self.assertTrue(tree.startswith(b"\0BContextDependency "))
        self.assertEqual((tree, n), _native.build_tree(data, roots, text, raw_topo, *args))
        _, n = _native.build_tree(data, roots, binary, TOPO, (2, 1), (5, 0., 1.e10, False, True))
        self.assertEqual(n, 1)
        _, n = _native.build_tree(data, [(True, False, [1, 2, 3])], binary, TOPO, *args)
        self.assertEqual(n, 1)
        with self.assertRaises(ValueError):
            _native.compile_questions(TOPO, [[1, 1]], 3, 1, 0, True)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires a trained upstream Mini LibriSpeech recipe")
    def test_native_5h_clustering_and_full_tree(self):
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        lang = s5 / "data/lang_nosp"
        exp = s5 / "exp/tri1"
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            env = dict(os.environ, PATH=f"{native}:{os.environ['PATH']}")
            def run(command, *args):
                subprocess.run([native / command, *args], cwd=s5, env=env, capture_output=True, check=True)
            if (source := os.environ.get("KALDI_RUST_TREE_STATS")):
                stats = Path(source).resolve()
            else:
                # Regenerate the five statistics shards discarded by train_deltas.sh.
                for j in range(1, 6):
                    data = s5 / f"data/train_clean_5/split5/{j}"
                    pipe = (f"ark,s,cs:apply-cmvn --utt2spk=ark:{data}/utt2spk scp:{data}/cmvn.scp "
                            f"scp:{data}/feats.scp ark:- | add-deltas ark:- ark:- |")
                    run("acc-tree-stats", "--ci-phones=1:2:3:4:5:6:7:8:9:10", "exp/mono_ali_train_clean_5/final.mdl",
                        pipe, f"ark:gunzip -c exp/mono_ali_train_clean_5/ali.{j}.gz|", work / f"{j}.acc")
                stats = work / "treeacc"
                run("sum-tree-stats", stats, *(work / f"{j}.acc" for j in range(1, 6)))
            inputs = [str(stats), str(lang / "phones/sets.int")]
            _cluster([*inputs, str(work / "rust.questions")])
            run("cluster-phones", *inputs, work / "native.questions")
            def sets(name):
                return [list(map(int, line.split())) for line in (work / name).read_text().splitlines()]
            self.assertEqual(sets("rust.questions"), sets("native.questions"))
            self.assertEqual(len(sets("rust.questions")), 80)
            # An arbitrary numbering of k-means classes represents the same partition.
            for k in (2, 3, 5, 8):
                args = [f"--num-classes={k}", "--mode=k-means", *inputs]
                _cluster([*args, str(work / "rust.kmeans")])
                run("cluster-phones", *args, work / "native.kmeans")
                self.assertEqual(sorted(sets("rust.kmeans")), sorted(sets("native.kmeans")))
            combined = (work / "rust.questions").read_bytes() + (lang / "phones/extra_questions.int").read_bytes()
            (work / "all.questions").write_bytes(combined)
            _compile(list(map(str, [lang / "topo", work / "all.questions", work / "rust.qst"])))
            self.assertEqual((work / "rust.qst").read_bytes(), (exp / "questions.qst").read_bytes())
            inputs = list(map(str, [stats, lang/"phones/roots.int", work/"rust.qst", lang/"topo"]))
            for tag, opts in (("split", ["--cluster-thresh=0", "--round-num-leaves=false"]),
                              ("full", ["--cluster-thresh=-1"])):
                args = ["--max-leaves=2000", *opts, *inputs]
                _build([*args, str(work / "rust.tree")])
                run("build-tree", *args, work / "native.tree")
                self.assertEqual((work / "rust.tree").read_bytes(), (work / "native.tree").read_bytes(), tag)
            self.assertEqual((work / "rust.tree").read_bytes(), (exp / "tree").read_bytes())
