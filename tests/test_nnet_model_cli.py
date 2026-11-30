import contextlib
import io
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from kaldi_rust import ChainTdnn, _native
from kaldi_rust.feature_cli import iter_matrices
from kaldi_rust.nnet_model_cli import (
    am_adjust_priors_main, am_copy_main, am_info_main, am_init_main, average_main, compute_main,
    copy_main, info_main,
)


class TestNnetModelCommands(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / "input.raw"
        # Explicit parameters make edge replication and affine bias terms visible.
        self.model.write_text("<Nnet3> \n" + """input-node name=input dim=1
component-node name=hidden component=h input=Append(Offset(input, -1), input, Offset(input, 1))
component-node name=relu component=r input=hidden
component-node name=logits component=f input=relu
output-node name=output input=logits objective=linear

<NumComponents> 3
<ComponentName> h <AffineComponent> <LearningRate> 0.25 <LinearParams> [
 1 -2 3 ] <BiasParams> [ 0.5 ] </AffineComponent>
<ComponentName> r <RectifiedLinearComponent> <Dim> 1 <ValueAvg> [ 2 ] <DerivAvg> [ 0.5 ]
<Count> 42 <OderivRms> [ 1.5 ] <OderivCount> 4 <NumDimsSelfRepaired> 2
<NumDimsProcessed> 3 </RectifiedLinearComponent>
<ComponentName> f <AffineComponent> <LearningRate> 0.75 <LinearParams> [
 0.25
 -0.125 ] <BiasParams> [ 0.5 1 ] </AffineComponent>
</Nnet3>
""")
        self.feats = self.root / "feats.ark"
        self.feats.write_text("single [ 2 ]\nempty [ ]\nseries [ 1\n 2\n -2\n 3\n 4 ]\n")

    def test_subsample_and_scale_with_padded_edges_and_short_final_chunk(self):
        ark, scp = self.root / "out", self.root / "out.scp"
        args = ["--apply-exp=true", "--frame-subsampling-factor=2", "--frames-per-chunk=3",
                "--acoustic-scale=0.5", str(self.model), f"ark:{self.feats}", f"ark,scp:{ark},{scp}"]
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            self.assertEqual(compute_main(args), 0)
        self.assertIn("Done 2 utterances, failed for 1", log.getvalue())
        rows = dict(iter_matrices(f"scp:{scp}"))
        self.assertEqual(set(rows), {"single", "series"})
        self.assertEqual(len(rows["series"]), 3)
        for key, hidden in [("single", [4.5]), ("series", [5.5, 15.5, 7.5])]:
            for (a, b), h in zip(rows[key], hidden):
                self.assertAlmostEqual(a, math.exp((0.25 * h + 0.5) * 0.5), places=5)
                self.assertAlmostEqual(b, math.exp((-0.125 * h + 1) * 0.5), places=6)

    def test_copy_preserves_statistics_and_applies_edits_in_order(self):
        edits = self.root / "edits"
        edits.write_text("rename-node new-name=pdfs old-name=output  # first rename\n")
        copied = self.root / "copy.raw"
        copy_main(["--edits-config", str(edits), "--edits=rename-node old-name=pdfs new-name=output",
                   "--scale=0.5", "--learning-rate=0.125", str(self.model), str(copied)])
        binary = copied.read_bytes()
        self.assertTrue(binary.startswith(b"\0B"))
        preserved = ChainTdnn.from_bytes(binary).to_bytes(False).decode().split()
        for tag, value in [("<Count>", "21"), ("<OderivCount>", "2"), ("<NumDimsProcessed>", "1.5")]:
            self.assertEqual(preserved[preserved.index(tag) + 1], value)
        self.assertEqual(preserved.count("0.125"), 3)
        before = copied.read_bytes()
        with self.assertRaisesRegex(ValueError, "duplicate node name"):
            copy_main(["--edits=rename-node old-name=output new-name=hidden", str(self.model), str(copied)])
        self.assertEqual(copied.read_bytes(), before)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires Kaldi nnet3 binaries")
    def test_reference_model_copy_and_compute(self):
        bins = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        copy_args = ["--edits=rename-node old-name=hidden new-name=affine",
                     "--scale=0.25", "--learning-rate=0.375", str(self.model)]
        rust = self.root / "rust.raw"
        ref = self.root / "ref.raw"
        copy_main([*copy_args, str(rust)])
        def run(name, *args):
            return subprocess.run([bins / name, *args], capture_output=True, check=True).stdout
        run("nnet3-copy", *copy_args, ref)
        for raw in [self.model, rust]:
            report = io.StringIO()
            with contextlib.redirect_stdout(report):
                info_main([str(raw)])
            self.assertEqual(report.getvalue().encode(), run("nnet3-info", raw))
        many = self.root / "many.raw"
        ChainTdnn(7, 16, 11, [-1, 0, 1]).save(many, True)
        report = io.StringIO()
        with contextlib.redirect_stdout(report):
            info_main([str(many)])
        self.assertEqual(report.getvalue().encode(), run("nnet3-info", many))
        self.assertEqual(run("nnet3-copy", "--binary=false", rust, "-"),
                         run("nnet3-copy", "--binary=false", ref, "-"))
        for f, chunk, exp in [(1, 50, "false"), (2, 3, "true"), (7, 1, "false")]:
            with self.subTest(subsampling=f, chunk=chunk, exp=exp):
                args = ["--use-gpu=no", f"--apply-exp={exp}", "--acoustic-scale=0.56",
                        f"--frame-subsampling-factor={f}", f"--frames-per-chunk={chunk}",
                        str(rust), f"ark:{self.feats}"]
                a, b = self.root / "rust.ark", self.root / "ref.ark"
                compute_main([*args, f"ark:{a}"])
                run("nnet3-compute", *args, f"ark:{b}")
                got, ref_rows = list(iter_matrices(f"ark:{a}")), list(iter_matrices(f"ark:{b}"))
                self.assertEqual([k for k, _ in got], [k for k, _ in ref_rows])
                for (_, rows), (_, other) in zip(got, ref_rows):
                    self.assertEqual(len(rows), len(other))
                    self.assertLess(max(abs(x-y) for l, r in zip(rows, other)
                                        for x, y in zip(l, r)), 1e-6)

        for threads in (1, 2):
            with self.subTest(threads=threads):
                args = [f"--num-threads={threads}", "--weights=2:1:3:2",
                        str(self.model), str(rust), str(self.model), str(rust)]
                averaged, reference = self.root / "average.raw", self.root / "average-ref.raw"
                average_main([*args, str(averaged)])
                run("nnet3-average", *args, reference)
                self.assertEqual(run("nnet3-copy", "--binary=false", averaged, "-"),
                                 run("nnet3-copy", "--binary=false", reference, "-"))

    def test_average_weights_and_first_model_learning_rate(self):
        scaled, averaged = self.root / "scaled.raw", self.root / "averaged.raw"
        copy_main(["--scale=0.5", "--learning-rate=0.125", str(self.model), str(scaled)])
        average_main(["--weights=3:1", "--binary=false", str(self.model), str(scaled), str(averaged)])
        tokens = averaged.read_text().split()
        self.assertEqual(tokens[tokens.index("<Count>") + 1], "36.75")
        rates = [float(tokens[i + 1]) for i, t in enumerate(tokens) if t == "<LearningRate>"]
        self.assertEqual(rates, [0.25, 0.75])
        self.assertEqual(tokens[tokens.index("<LinearParams>") + 2], "0.875")

    def test_acoustic_model_priors_and_replacement(self):
        topo = ("<Topology> <TopologyEntry> <ForPhones> 1 2 </ForPhones> "
                "<State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State> "
                "<State> 1 </State> </TopologyEntry> </Topology>")
        trans, tree = _native.initialize_mono(topo, 1)
        src, ctx, topology = [self.root / n for n in ("gmm.mdl", "tree", "topo")]
        src.write_bytes(trans)
        ctx.write_bytes(tree)
        topology.write_text(topo)
        one, two, am = [self.root / n for n in ("one.mdl", "two.mdl", "adjusted.mdl")]
        am_init_main([str(src), str(self.model), str(one)])
        am_init_main([str(ctx), str(topology), str(self.model), str(two)])
        self.assertEqual(one.read_bytes(), two.read_bytes())
        counts = self.root / "counts"
        counts.write_bytes(b"\0BFV " + struct.pack("<Bi2f", 4, 2, 1., 3.))
        am_adjust_priors_main(["--binary=false", str(one), str(counts), str(am)])
        self.assertIn("<Priors> [ 0.25 0.75 ]", am.read_text())
        rows = self.root / "probabilities.ark"
        compute_main(["--use-priors=true", "--acoustic-scale=0.5", str(am),
                      f"ark:{self.feats}", f"ark:{rows}"])
        expected = [(0.25 * 4.5 + 0.5 - math.log(0.25)) * 0.5,
                    (-0.125 * 4.5 + 1 - math.log(0.75)) * 0.5]
        for got, target in zip(dict(iter_matrices(f"ark:{rows}"))["single"][0], expected):
            self.assertAlmostEqual(got, target, places=6)
        replacement = self.root / "replacement.raw"
        ChainTdnn(1, 2, 3, [0]).save(replacement)
        am_copy_main(["--binary=false", "--set-raw-nnet", str(replacement), str(am), str(two)])
        self.assertIn("<Priors> [ ]", two.read_text())
        am_copy_main(["--raw=true", str(two), str(one)])
        self.assertEqual(ChainTdnn.load(one).num_pdfs, 3)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires Kaldi nnet3 binaries")
    def test_reference_chain_tree_transitions_and_priors(self):
        bins = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        # The right-context phone selects a correlated forward and self-loop pdf.
        # A Cartesian product would introduce two spurious pairs per phone.
        def i(value):
            return struct.pack("<Bi", 4, value)
        def table(key, children):
            return b"TE " + i(key) + struct.pack("<BI", 252, len(children)) + b"( " + b"".join(children) + b") "
        nodes = table(-1, [table(2, [b"CE " + i(j) for j in group]) for group in [(0, 1, 0), (1, 0, 1)]])
        tree = self.root / "tree"
        tree.write_bytes(b"\0BContextDependency " + i(3) + i(1) + b"ToPdf " + nodes + b"EndContextDependency ")
        topo = self.root / "topo"
        topo.write_text("<Topology> <TopologyEntry> <ForPhones> 1 2 </ForPhones> "
                        "<State> 0 <ForwardPdfClass> 0 <SelfLoopPdfClass> 1 "
                        "<Transition> 0 0.5 <Transition> 1 0.5 </State> "
                        "<State> 1 </State> </TopologyEntry> </Topology>")
        rust, native = self.root / "rust.mdl", self.root / "native.mdl"
        counts = self.root / "counts"
        counts.write_text("[ 1 3 ]\n")
        args = [str(tree), str(topo), str(self.model)]
        am_init_main([*args, str(rust)])
        def run(name, *args):
            result = subprocess.run([bins / name, *args], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            return result.stdout
        run("nnet3-am-init", *args, native)
        self.assertEqual(rust.read_bytes(), native.read_bytes())
        am_adjust_priors_main([str(rust), str(counts), str(rust)])
        run("nnet3-am-adjust-priors", native, counts, native)
        self.assertEqual(rust.read_bytes(), native.read_bytes())
        report = io.StringIO()
        with contextlib.redirect_stdout(report):
            am_info_main([str(rust)])
        self.assertEqual(report.getvalue().encode(), run("nnet3-am-info", native))
        for flags in [["--raw=true", "--scale=0.125"], [f"--set-raw-nnet={self.model}"],
                      ["--binary=false"]]:
            r, n = self.root / "r.out", self.root / "n.out"
            am_copy_main([*flags, str(rust), str(r)])
            run("nnet3-am-copy", *flags, native, n)
            if "--binary=false" in flags:
                self.assertEqual(run("nnet3-am-copy", r, "-"), run("nnet3-am-copy", n, "-"))
            else:
                self.assertEqual(r.read_bytes(), n.read_bytes())
        feats = f"ark:{self.feats}"
        a, b = self.root / "rust-scores.ark", self.root / "ref-scores.ark"
        flags = ["--use-gpu=no", "--use-priors=true", "--acoustic-scale=0.45", "--apply-exp=true"]
        compute_main([*flags, str(rust), feats, f"ark:{a}"])
        run("nnet3-compute", *flags, native, feats, f"ark:{b}")
        for (key, rows), (key2, other) in zip(iter_matrices(f"ark:{a}"), iter_matrices(f"ark:{b}"), strict=True):
            self.assertEqual(key, key2)
            for l, r in zip(rows, other, strict=True):
                for x, y in zip(l, r, strict=True):
                    self.assertAlmostEqual(x, y, places=5)
