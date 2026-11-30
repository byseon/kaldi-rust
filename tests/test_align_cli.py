import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


def integer(value):
    return struct.pack("<Bi", 4, value)


def vector(values):
    return b"FV " + integer(len(values)) + struct.pack(f"<{len(values)}f", *values)


def fm(rows):
    return (b"FM " + integer(len(rows)) + integer(len(rows[0]))
            + b"".join(struct.pack(f"<{len(row)}f", *row) for row in rows))


def model():
    topology = (integer(1) + struct.pack("<i", 1) + integer(2) + struct.pack("<2i", -1, 0)
                + integer(1) + integer(2) + integer(0) + integer(2)
                + integer(0) + struct.pack("<Bf", 4, 0.75)
                + integer(1) + struct.pack("<Bf", 4, 0.25) + integer(-1) + integer(0))
    return (b"\0B<TransitionModel> <Topology> " + topology
            + b"</Topology> <Triples> " + integer(1) + integer(1) + integer(0) + integer(0)
            + b"</Triples> <LogProbs> " + vector([0, math.log(0.75), math.log(0.25)])
            + b"</LogProbs> </TransitionModel> <DIMENSION> " + integer(1)
            + b"<NUMPDFS> " + integer(1) + b"<DiagGMM> <WEIGHTS> " + vector([1])
            + b"<MEANS_INVVARS> " + fm([[0]]) + b"<INV_VARS> " + fm([[1]]) + b"</DiagGMM> ")


def graph():
    # VectorFst starts at state 1, with an emitting self-loop and exit to state 0.
    return (b"\xd6\xfd\xb2\x7e" + struct.pack("<i", 6) + b"vector" + struct.pack("<i", 8)
            + b"standard" + struct.pack("<iiQqqq", 2, 0, 0, 1, 2, 0)
            + struct.pack("<fq", 0, 0) + struct.pack("<fq", math.inf, 2)
            + struct.pack("<iifi", 1, 0, 0, 1) + struct.pack("<iifi", 2, 1, 0, 0))


class AlignCliTest(unittest.TestCase):
    def test_alignment_model_pipe_graph_archive_and_output_scores(self):
        from kaldi_rust.align_cli import _align
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            mdl, graphs, feats = [folder/n for n in ("model", "graphs", "feats")]
            mdl.write_bytes(model())
            graphs.write_bytes(b"missing " + graph() + b"u " + graph() + b"v " + graph())
            feats.write_bytes(b"v \0B" + fm([[1]]) + b"u \0B" + fm([[0], [1], [0]]))
            ali, score = folder/"ali", folder/"score"
            _align(["--acoustic-scale=0.5", "--self-loop-scale=0.1", "--transition-scale=1",
                    "--beam=10", "--retry-beam=40", "--careful=false", f"cat {mdl} |",
                    f"ark:{graphs}", f"ark:{feats}", f"ark,t:{ali}", f"ark:{score}"])
            self.assertEqual([line.split() for line in ali.read_text().splitlines()],
                             [["u","1","1","2"], ["v","2"]])
            # BaseFloat scores are framed as tagged scalars.
            raw = score.read_bytes()
            self.assertEqual(raw[:5], b"u \0B\x04")
            self.assertEqual(raw[9:14], b"v \0B\x04")
            expected = 0.5 * (-1.5 * math.log(2*math.pi) - 0.5)
            expected += 0.1 * (2*math.log(0.75)+math.log(0.25))
            self.assertAlmostEqual(struct.unpack_from("<f",raw,5)[0], expected, places=5)
            # Native Int32VectorHolder uses a marker for each integer.
            _align([str(mdl), f"ark:{graphs}", f"ark:{feats}", f"ark:{ali}"])
            self.assertTrue(ali.read_bytes().startswith(
                b"u \0B" + integer(3) + integer(1) + integer(1) + integer(2)))

    def test_rejects_damaged_graph(self):
        from kaldi_rust.align_cli import _align
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            (folder/"mdl").write_bytes(model())
            (folder/"g").write_bytes(b"u "+graph()[:-1])
            (folder/"f").write_bytes(b"u \0B"+fm([[0]]))
            with self.assertRaises(ValueError):
                _align([str(folder/"mdl"), f"ark:{folder}/g",f"ark:{folder}/f",f"ark:{folder}/o"])

    def test_boost_silence_preserves_pdf_parameters_and_applies_selected_weights(self):
        from kaldi_rust import read_gmm_pdfs
        from kaldi_rust.align_cli import _boost
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "source.mdl"
            target = folder / "out.mdl"
            source.write_bytes(model())
            _boost(["--boost=1.25", "1", str(source), str(target)])
            [pdf] = read_gmm_pdfs(target)
            self.assertEqual((pdf.weights, pdf.means, pdf.variances), ([1.25], [[0]], [[1]]))
            _boost(["--boost=2", "", str(target), str(source)])
            self.assertEqual(read_gmm_pdfs(source)[0].weights, [1.25])

    @unittest.skipUnless(os.environ.get("KALDI_RUST_MINI_LIBRISPEECH") and
                         os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires trained reference monophones")
    def test_real_compiled_graph_and_native_aligner(self):
        import gzip
        from kaldi_rust.align_cli import _align, _boost, _graphs
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        mono = s5 / "exp/mono"
        data = s5 / "data/train_500short/split5/1"
        def run(tool, *args):
            proc = subprocess.run([native / tool, *args], cwd=s5, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            with gzip.open(mono / "fsts.1.gz") as archive:
                (work / "all.fsts").write_bytes(archive.read())
            stream = _graphs(f"ark:{work}/all.fsts")
            try:
                key, graph_bytes = next(stream)
            finally:
                stream.close()
            (work / "graph").write_bytes(key.encode() + b" " + graph_bytes)
            input_features = dict(line.split(maxsplit=1) for line in (data / "feats.scp").read_text().splitlines())
            (work / "feats.scp").write_text(f"{key} {input_features[key]}\n")
            run("apply-cmvn", f"--utt2spk=ark:{data}/utt2spk", f"scp:{data}/cmvn.scp",
                f"scp:{work}/feats.scp", f"ark:{work}/norm")
            run("add-deltas", f"ark:{work}/norm", f"ark:{work}/features")
            flags = ["--acoustic-scale=0.1", "--transition-scale=1", "--self-loop-scale=0.1",
                     "--beam=10", "--retry-beam=40"]
            run("gmm-boost-silence", "--boost=1.25", "1", mono / "final.mdl", work / "native.mdl")
            _boost(["--boost=1.25", "1", str(mono / "final.mdl"), str(work / "rust.mdl")])
            run("gmm-align-compiled", *flags, work / "native.mdl", f"ark:{work}/graph",
                f"ark:{work}/features", f"ark:{work}/native.ali", f"ark,t:{work}/native.score")
            _align([*flags, str(work / "rust.mdl"), f"ark:{work}/graph", f"ark:{work}/features",
                    f"ark:{work}/rust.ali", f"ark,t:{work}/rust.score"])
            self.assertEqual((work/"rust.ali").read_bytes(), (work/"native.ali").read_bytes())
            native_score = float((work/"native.score").read_text().split()[1])
            rust_score = float((work/"rust.score").read_text().split()[1])
            self.assertAlmostEqual(rust_score, native_score, delta=0.02)

    def test_faster_decoder_keeps_minimum_active_paths_on_small_graph(self):
        from kaldi_rust import _native
        fst = (graph()[:26] + struct.pack("<iiQqqq", 2, 0, 0, 0, 4, 0)
               + struct.pack("<fq", math.inf, 2) + struct.pack("<iifi", 1, 0, 0, 1)
               + struct.pack("<iifi", 2, 0, 50, 2)
               + struct.pack("<fq", math.inf, 1) + struct.pack("<iifi", 1, 0, 0, 1)
               + struct.pack("<fq", math.inf, 1) + struct.pack("<iifi", 1, 0, 0, 3)
               + struct.pack("<fq", 0, 0))
        result = _native._AlignmentModel(model(), 1, 1).align(
            fst, b"\0B" + fm([[0], [0]]), 1, 1, 0)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], [2, 1])
