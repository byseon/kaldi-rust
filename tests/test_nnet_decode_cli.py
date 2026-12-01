import array
import contextlib
import io
import re
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from kaldi_rust import ChainGraph, ChainTdnn, _native
from kaldi_rust.chain_examples import iter_chain_batches
from kaldi_rust.chain_train_cli import train_main, train2_main
from kaldi_rust.chain_example_cli import merge_main
from kaldi_rust.feature_cli import _objects
from kaldi_rust.lattice_cli import iter_lattices
from kaldi_rust.nnet_decode_cli import latgen_main, parallel_main
from kaldi_rust.nnet_model_cli import _split_am, am_init_main, compute_main
from test_align_cli import fm, graph, integer, model, vector
from test_chain_examples import example_bytes


def branched_model():
    config = """<Nnet3>
input-node name=input dim=1
input-node name=ivector dim=1
component-node name=h component=h input=Append(Offset(input,-1),input,ReplaceIndex(ivector,t,0))
component-node name=r component=r input=h
component-node name=n component=n input=r
component-node name=c component=c input=n
output-node name=output input=c objective=linear
component-node name=a component=a input=n
component-node name=x component=x input=a
output-node name=output-xent input=x objective=linear

""".replace("<Nnet3>\n", "<Nnet3> \n").encode()

    def affine(rows, bias):
        return b"<AffineComponent> <LearningRate> " + struct.pack("<Bf", 4, 0.001) + (
            b"<LinearParams> " + fm(rows) + b"<BiasParams> " + vector(bias) + b"</AffineComponent> ")

    def nonlinear(kind):
        return b"<" + kind + b"> <Dim> " + integer(2) + b"</" + kind + b"> "
    components = {
        "h": affine([[.5, -.4, .2], [.3, .25, .5]], [.25, .8]),
        "r": nonlinear(b"RectifiedLinearComponent"),
        "n": (b"<NormalizeComponent> <InputDim> " + integer(2) + b"<TargetRms> " +
              struct.pack("<Bf", 4, .5) + b"<AddLogStddev> F</NormalizeComponent> "),
        "c": affine([[.3, .8], [-.4, 1.2]], [.7, -.1]),
        "a": affine([[.6, -.3], [.1, .4]], [.2, -.25]),
        "x": nonlinear(b"LogSoftmaxComponent"),
    }
    return (b"\0B" + config + b"<NumComponents> " + integer(len(components))
            + b"".join(b"<ComponentName> " + k.encode() + b" " + v for k,v in components.items())
            + b"</Nnet3> ")


class NeuralLatticeTest(unittest.TestCase):
    def test_serial_parallel_and_graph_tables_preserve_search_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            trans = _native.copy_transition_model(model(), True)
            net = ChainTdnn(1, 3, 1, [-1, 0], 9)
            priors = [0.5]
            (root/"am").write_bytes(trans + _native._tdnn_write_am(net, priors, True))
            (root/"graph").write_bytes(graph())
            (root/"graphs").write_bytes(b"missing " + graph() + b"first " + graph() + b"last " + graph())
            feats = [[1.], [-2.], [3.], [4.], [0.]]
            feature = b"\0B" + fm(feats)
            empty = b"\0BFM " + integer(0) * 2
            (root/"feats").write_bytes(b"first " + feature + b"empty " + empty + b"last " + feature)
            native = _native._MappedLatticeDecoder(trans, graph(), net.num_pdfs)
            scores = net._decode_scores(feature, 2, 3, priors)
            self.assertEqual(native.decode_scores(scores, .3, 12., 0, 100, .5, False),
                             ([1], [1, 1, 2], True))
            for i, (run, opts, fst) in enumerate([
                (latgen_main, ["--determinize-lattice=false"], str(root/"graph")),
                (parallel_main, ["--num-threads=2"], "ark:" + str(root/"graphs")),
            ]):
                stream = f"ark:{root}/lat{i}"
                args = ["--frame-subsampling-factor=2", "--frames-per-chunk=3", "--acoustic-scale=0.3",
                        *opts, str(root/"am"), fst, f"ark:{root}/feats", stream, f"ark,t:{root}/words",
                        f"ark,t:{root}/ali"]
                self.assertEqual(run(args), 0)
                self.assertEqual([line.rstrip() for line in (root/"words").read_text().splitlines()], ["first 1", "last 1"])
                self.assertEqual([line.rstrip() for line in (root/"ali").read_text().splitlines()], ["first 1 1 2", "last 1 1 2"])
                for key, lat in iter_lattices(stream):
                    self.assertEqual(lat.compact, bool(i))
                    self.assertEqual(lat.best_path(.3), ([1], [1, 1, 2]))
                    total = lat.forward_backward(.3)[1]
                    expected = sum(v[0] for v in net.compute(feats, 2, 3, .3, False, priors))
                    self.assertAlmostEqual(total, expected, places=5)

    def test_sgd_all_active_heads_and_shared_normalized_hidden_layer(self):
        raw = branched_model()
        features = [[[.1], [.25], [.7]]]
        labels = ChainGraph.linear(2, [0, 1])
        den = ChainGraph(1, 2, [(0, 0, 0, 0.), (0, 0, 1, 0.)], [0.], [0.])
        def run(bytes_, rate):
            net = _native._FeedForwardNnet(bytes_)
            mmi, xent = net.train_minibatch_sgd(features, [[.9]], [[1, 2]], labels,
                                                den, "output", [], 1., .2, 0., 0., 0., rate)
            return net.to_bytes(), (mmi + .2 * xent) * 2
        trained, _ = run(raw, .05)
        self.assertEqual(_native._FeedForwardNnet(trained).to_bytes(), trained)
        def weight(blob, offset):
            return struct.unpack_from("<f", blob, offset)[0]
        for name in ("h", "c", "a"):
            at = raw.index(b"<LinearParams> ", raw.index(b"<ComponentName> " + name.encode() + b" "))
            at += len(b"<LinearParams> FM ") + 10
            value = weight(raw, at)
            epsilon = .002
            def objective(delta):
                perturbed = bytearray(raw)
                struct.pack_into("<f", perturbed, at, value+delta)
                return run(bytes(perturbed), 0.)[1]
            expected = (objective(epsilon) - objective(-epsilon)) / (2*epsilon)
            actual = (weight(trained, at)-value)/.05
            self.assertAlmostEqual(actual, expected, delta=5e-5)

    def test_indexed_ivector_input_and_chunk_midpoint(self):
        archive = example_bytes()
        extra = (b"<NnetIo> ivector <I1V> " + integer(1) + bytes([0])
                 + fm([[.375]]) + b"</NnetIo> ")
        archive = archive.replace(b"<NumInputs> "+integer(1), b"<NumInputs> "+integer(2))
        batch, = iter_chain_batches(io.BytesIO(archive.replace(b"<NumOutputs>", extra+b"<NumOutputs>")))
        self.assertEqual(batch.ivectors, [[.375]])
        net = _native._FeedForwardNnet(branched_model())
        features = b"\0B" + fm([[.2]] * 9)
        online = b"\0B" + fm([[.1], [.2], [.3], [.4], [.5]])
        def rows(iv=None, ivs=None):
            return _native._decode_feature_matrix(net.scores(features, 2, 3, iv, ivs, 2))
        self.assertEqual(rows(ivs=online), rows([.1])[:2] + rows([.3])[2:4] + rows([.5])[4:])
        with self.assertRaisesRegex(ValueError, "unsupported nnet3 component"):
            _native._FeedForwardNnet(branched_model().replace(b"<NormalizeComponent>", b"<UnknownComponent>", 1))

    def test_stacked_model_commands_trainer_pipes_and_request_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"raw").write_bytes(branched_model())
            (root/"trans").write_bytes(model())
            am_init_main([str(root/"trans"), str(root/"raw"), str(root/"am")])
            (root/"feats").write_bytes(b"u \0B" + fm([[.25],[.5]]))
            (root/"ivs").write_text("spk [ .375 ]\n")
            (root/"utt2spk").write_text("u spk\n")
            self.assertEqual(compute_main(["--use-priors=true", f"--ivectors=ark:{root}/ivs",
                              f"--utt2spk=ark:{root}/utt2spk", str(root/"am"),
                              f"ark:{root}/feats", f"ark:{root}/scores"]), 0)
            _, obj = next(_objects(f"ark:{root}/scores"))
            expected = _native._FeedForwardNnet(branched_model()).scores(
                b"\0B"+fm([[.25],[.5]]), 1, 50, [.375])
            self.assertEqual(obj, expected)
            data = example_bytes().replace(b"<NumInputs> "+integer(1), b"<NumInputs> "+integer(2))
            vector_input = b"<NnetIo> ivector <I1V> " + integer(1) + bytes([0]) + fm([[.375]]) + b"</NnetIo> "
            (root/"egs").write_bytes(data.replace(b"<NumOutputs>", vector_input+b"<NumOutputs>"))
            (root/"den").write_bytes(_native.fst_compile("0 0 1\n0 0 2\n0\n", "", "", "", True, True, False, False))
            args = ["--optimizer=sgd", "--learning-rate=.0001", "--xent-regularize=.1",
                    "--l2-regularize-factor=.5", f"cat {root}/raw |", str(root/"den"),
                    f"ark:cat {root}/egs |"]
            train_main([f"--write-cache={root}/cache", *args, f"| cat > {root}/cold"])
            train_main([f"--read-cache={root}/cache", *args, str(root/"warm")])
            self.assertNotEqual((root/"warm").read_bytes(), (root/"raw").read_bytes())
            self.assertEqual((root/"cold").read_bytes(), (root/"warm").read_bytes())

    @unittest.skipUnless(os.environ.get("KALDI_RUST_STAGE9_S5") and os.environ.get("KALDI_RUST_NATIVE_BIN"),
                         "requires original Kaldi stage-9 acoustic model, features, graph and i-vectors")
    def test_original_stage9_scores_and_best_path_against_kaldi(self):
        base = Path(os.environ["KALDI_RUST_STAGE9_S5"])
        binary = Path(os.environ["KALDI_RUST_NATIVE_BIN"])
        acoustic = base/"exp/chain2/tdnn1a_sp/final.mdl"
        hclg = base/"exp/chain2/tree_sp/graph_tgsmall/HCLG.fst"
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            feat = tmp/"feat.scp"
            feat.write_text((base/"data/dev_clean_2_hires/feats.scp").read_text().splitlines()[0]+"\n")
            iv = base/"exp/nnet3/ivectors_dev_clean_2_hires/ivector_online.scp"
            key, obj = next(_objects(f"scp:{feat}"))
            ivs = dict(line.split(maxsplit=1) for line in iv.read_text().splitlines())
            (tmp/"iv.scp").write_text(f"{key} {ivs[key]}\n")
            _, iobj = next(_objects(f"scp:{tmp}/iv.scp"))
            flags = ["--online-ivector-period=10", "--frames-per-chunk=140", "--frame-subsampling-factor=3",
                     f"--online-ivectors=scp:{tmp}/iv.scp"]
            subprocess.run([binary/"nnet3-compute", "--use-priors=true", "--use-gpu=no", *flags,
                            acoustic, f"scp:{feat}", f"ark:{tmp}/ref"], capture_output=True, check=True)
            _, ref = next(_objects(f"ark:{tmp}/ref"))
            _, body = _split_am(acoustic.read_bytes())
            out = _native._FeedForwardNnet(body).scores(obj, 3, 140, None, iobj, 10)
            self.assertEqual(out[:15], ref[:15])
            self.assertLess(max(abs(x-y) for x,y in zip(memoryview(ref)[15:].cast("f"),
                                                       memoryview(out)[15:].cast("f"))), 1e-4)
            flags += ["--min-active=20", "--max-active=1200", "--beam=12", "--lattice-beam=5",
                      "--acoustic-scale=1", "--allow-partial=true", str(acoustic), str(hclg), f"scp:{feat}"]
            for name in ("ref", "rust"):
                args = [*flags, f"ark:{tmp}/{name}.lat", f"ark,t:{tmp}/{name}.words", f"ark,t:{tmp}/{name}.ali"]
                if name == "ref":
                    subprocess.run([binary/"nnet3-latgen-faster", *args], capture_output=True, check=True)
                else:
                    self.assertEqual(latgen_main(args), 0)
            for suffix in ("words", "ali"):
                self.assertEqual((tmp/f"ref.{suffix}").read_bytes(), (tmp/f"rust.{suffix}").read_bytes())


    @unittest.skipUnless(os.environ.get("KALDI_RUST_STAGE9_S5") and os.environ.get("KALDI_RUST_NATIVE_BIN"),
                         "requires original stage-9 TDNN, randomized training examples and native trainer")
    def test_stacked_natural_gradient_against_kaldi(self):
        s5 = Path(os.environ["KALDI_RUST_STAGE9_S5"]).resolve()
        stage = s5 / "exp/chain2/tdnn1a_sp"
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        # Isolate preconditioning from the two computation schedulers' random
        # ReLU repair masks. Every original affine and both output heads remain.
        source = re.sub(rb"(<SelfRepairScale> \x04)....", lambda m: m[1]+bytes(4),
                        (stage/"6.raw").read_bytes(), flags=re.DOTALL)
        def parameters(blob):
            values = {}
            for name,h,w,start,width,bias,bw,*_ in _native._FeedForwardNnet(blob).parameter_ranges():
                self.assertEqual((width,bw), (4,4))
                data = array.array("f")
                data.frombytes(blob[start:start+h*w*4])
                data.frombytes(blob[bias:bias+h*4])
                values[name] = data
            return values
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            model = tmp / "initial.raw"
            model.write_bytes(source)
            scp = tmp / "source.scp"
            selected = []
            for line in (stage/"egs/train.1.scp").read_text().splitlines()[:140]:
                key,location = line.split()
                selected.append(f"{key} {s5 / location}\n")
            scp.write_text("".join(selected))
            merged=tmp/"minibatches.scp"
            self.assertEqual(merge_main(["--minibatch-size=32",f"scp:{scp}",f"ark,scp:{tmp}/archive,{merged}"]),0)
            merged.write_text("".join(merged.read_text().splitlines(True)[:2]))
            args=["--use-gpu=no","--leaky-hmm-coefficient=.1","--xent-regularize=.1",
                  "--apply-deriv-weights=false","--out-of-range-regularize=0",str(model),
                  str(stage/"den_fsts"),f"scp:{merged}"]
            ref = subprocess.run([str(native/"nnet3-chain-train2"),*args,str(tmp/"reference.raw")],
                                 check=True,capture_output=True,text=True)
            rust_log=io.StringIO()
            with contextlib.redirect_stderr(rust_log):
                train2_main([*args,str(tmp/"actual.raw")])
            pattern=r"Overall average objective function for 'output-default' is ([-.0-9e+]+)"
            self.assertAlmostEqual(float(re.search(pattern,ref.stderr)[1]),
                                   float(re.search(pattern,rust_log.getvalue())[1]),places=4)
            initial=parameters(source)
            rust=parameters((tmp/"actual.raw").read_bytes())
            expected=parameters((tmp/"reference.raw").read_bytes())
            delta=sum(sum((v-w)**2 for v,w in zip(rust[k],expected[k])) for k in rust)
            scale=sum(sum((v-w)**2 for v,w in zip(expected[k],initial[k])) for k in rust)
            self.assertLess((delta/scale)**.5,.01)
