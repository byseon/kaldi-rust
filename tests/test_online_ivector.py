"""Online CMVN, PCA and diagonal UBM recipe commands, with optional Kaldi oracle."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from kaldi_rust import _native
from kaldi_rust import global_gmm_cli as gmm, online_cmvn_cli as online
from kaldi_rust.feature_cli import iter_matrices
from kaldi_rust.feature_cli import _Locations


class OnlineIvectorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.global_stats = self.dir / "global"
        self.global_stats.write_text("[ 10 20 10; 20 50 0 ]\n")
        self.feats = self.dir / "features"
        self.feats.write_text("z [ 3 6; 2 8; 4 4; 8 2 ]\na [ 2 4; 4 1 ]\n")
        self.ark = "ark:" + str(self.feats)

    def run_tool(self, fn, *args):
        with patch.object(sys, "argv", [fn.__name__, "--print-args=false", *map(str, args)]):
            self.assertEqual(fn(), 0)

    def matrix(self, path):
        loc = _Locations()
        try:
            return _native._decode_feature_matrix(loc.get(str(path)))
        finally:
            loc.close()

    def test_cmvn_causal_window_and_speaker_backoff(self):
        spk = self.dir / "spk"
        spk.write_text("s z a\n")
        out = "ark:" + str(self.dir / "norm")
        self.run_tool(online.apply_cmvn_online, "--spk2utt=ark:" + str(spk),
                      "--cmn-window=3", "--speaker-frames=2", "--global-frames=1", "--skip-dims=1",
                      self.global_stats, self.ark, out)
        frames = dict(iter_matrices(out))
        self.assertEqual([r[1] for r in frames["z"]], [6, 8, 4, 2])
        for value, expected in zip([r[0] for r in frames["z"]], [1, 0, 1, 8-14/3]):
            self.assertAlmostEqual(value, expected, places=6)
        self.assertAlmostEqual(frames["a"][0][0], 2-(2+2*17/4)/3, places=6)
        self.assertAlmostEqual(frames["a"][1][0], 4-(6+17/4)/3, places=6)

    def test_matrix_sum_and_whitened_pca(self):
        archive = self.dir / "stats"
        archive.write_text("a [ 2 3; 0 1 ]\nb [ 3 4; 1 2 ]\n")
        dest = self.dir / "sum"
        self.run_tool(online.matrix_sum, "ark:" + str(archive), dest)
        self.assertEqual(self.matrix(dest), [[5., 7.], [1., 3.]])
        reduced, full = self.dir / "pca", self.dir / "all"
        self.run_tool(online.est_pca, "--dim=1", "--normalize-mean=true", "--normalize-variance=true",
                      "--write-full-matrix=" + str(full), self.ark, reduced)
        transform = self.matrix(full)
        self.assertEqual(self.matrix(reduced), transform[:1])
        frames = [r for _, m in iter_matrices(self.ark) for r in m]
        projected = [[sum(a*x for a,x in zip(row, frame))+row[-1] for row in transform] for frame in frames]
        for d in range(2):
            self.assertAlmostEqual(sum(p[d] for p in projected)/len(frames), 0., places=6)
            for e in range(2):
                self.assertAlmostEqual(sum(p[d]*p[e] for p in projected)/len(frames), float(d == e), places=6)

    def test_global_gmm_selected_weighted_em_and_interchange(self):
        model = _native.DiagGmm([.5,.5], [[0.,0.],[5.,5.]], [[1.,1.],[1.,1.]])
        self.feats.write_text("z [ 3 6; 2 8; 4 4; 8 2 ]\na [ -2 4; 3 0 ]\n")
        initial = self.dir / "initial"
        initial.write_bytes(_native._write_global_gmm(model, True))
        select = self.dir / "gselect"
        self.run_tool(gmm.gmm_gselect, "--n=1", initial, self.ark, "ark,t:" + str(select))
        self.assertEqual(select.read_text().splitlines()[0].split(), ["z","1",";","1",";","1",";","1",";"])
        acc = self.dir / "acc"
        self.run_tool(gmm.gmm_global_acc_stats, "--gselect=ark:" + str(select), initial, self.ark, acc)
        summed = self.dir / "summed"
        self.run_tool(gmm.gmm_global_sum_accs, "--binary=false", summed, acc, acc)
        updated = self.dir / "updated"
        self.run_tool(gmm.gmm_global_est, "--min-gaussian-occupancy=0", initial, summed, updated)
        result = _native._read_global_gmm(updated.read_bytes())
        rows = [r for _, m in iter_matrices(self.ark) for r in m]
        for i, weight in enumerate(result.weights):
            ids = [min(range(2), key=lambda j: sum((v-model.means[j][d])**2 for d,v in enumerate(row))) for row in rows]
            keep = [r for j,r in zip(ids,rows) if j == i]
            self.assertAlmostEqual(weight,len(keep)/len(rows),places=6)
            for d in range(2):
                self.assertAlmostEqual(result.means[i][d],sum(r[d] for r in keep)/len(keep),places=5)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires upstream Kaldi reference executables")
    def test_upstream_cmvn_and_pca_differential(self):
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"])
        root = self.dir
        for f, cli, args in [
            ("apply-cmvn-online",online.apply_cmvn_online,["--norm-vars=true",self.global_stats,self.ark]),
            ("est-pca",online.est_pca,["--normalize-mean=true","--normalize-variance=true",self.ark]),
        ]:
            prefix = "ark:" if f.startswith("apply") else ""
            dest = lambda name: prefix+str(root/name)
            self.run_tool(cli,*args,dest("rust"))
            subprocess.run([native/f,*args,dest("ref")],capture_output=True,check=True)
            if prefix:
                left = [r for _,m in iter_matrices(dest("rust")) for r in m]
                right = [r for _,m in iter_matrices(dest("ref")) for r in m]
            else:
                left,right = self.matrix(root/"rust"),self.matrix(root/"ref")
            for a,b in zip(left,right,strict=True):
                sign = 1 if prefix or sum(x*y for x,y in zip(a,b))>=0 else -1
                for x,y in zip(a,b,strict=True):
                    self.assertAlmostEqual(x,sign*y,places=5)

    def test_extractor_posterior_moments_and_online_speaker_state(self):
        model = _native._IvectorExtractor.read(b"""<IvectorExtractor> <w> [ ] <w_vec> [ 1 ]
            <M> 1 [ 1 ] <SigmaInv> [ 1 ] <IvectorOffset> 2 </IvectorExtractor>""")
        feat = _native._encode_feature_matrix([[4], [2], [6]], False, False, 1)
        stats = _native._IvectorStats(model, True)
        post = [[(0, 1.)]] * 3
        self.assertTrue(stats.accumulate(model, feat, post, True))
        import re
        text = stats.bytes(False).decode()
        def field(name, value):
            match = re.search(fr"<{name}>\s*(?:1\s+)?\[\s*([^\]]+)\]", text)
            self.assertEqual(float(match.group(1)), value)
        # Posterior precision is 1+3, and posterior mean is (2+4+2+6)/4.
        for tag, value in [("gamma",3), ("Y",42), ("R",37.5), ("S",56),
                           ("IvectorSum",3.5), ("IvectorScatter",12.5)]:
            field(tag, value)
        for binary in (True, False):
            roundtrip = _native._IvectorStats.read(stats.bytes(binary))
            self.assertEqual(roundtrip.bytes(True), stats.bytes(True))
            updated = roundtrip.estimate(model, .01, .1, True)
            self.assertEqual(_native._IvectorExtractor.read(updated.bytes(binary)).bytes(True), updated.bytes(True))
        ubm = _native.DiagGmm([1.], [[0.]], [[1.]])
        state = _native._OnlineIvectorStats(model)
        self.assertEqual(state.extract(model, ubm, feat, feat, 2, 1, 0., 1., 0., 1, False, False),
                         [[1.], [1.5]])
        next_utt = _native._encode_feature_matrix([[0]], False, False, 1)
        self.assertEqual(state.extract(model, ubm, next_utt, next_utt, 2, 1, 0., 1., 0., 1, False, False),
                         [[0.]])

    def test_top_gaussian_posteriors_and_full_gmm(self):
        from kaldi_rust import ivector_cli
        from kaldi_rust.posterior_cli import iter_posteriors
        model = _native.DiagGmm([.4,.5,.1], [[2.],[0.],[8.]], [[1.],[2.],[1.]])
        path = self.dir / "gmm"
        path.write_text(model.to_text())
        self.feats.write_text("u [ 0; 2; 8 ]\n")
        output = "ark:" + str(self.dir / "post")
        self.run_tool(ivector_cli.gmm_global_get_post, "--n=2", "--min-post=.02", path, self.ark, output)
        post = dict(iter_posteriors(output))["u"]
        for x, frame in zip((0.,2.,8.), post):
            _, masses = model.component_posteriors([x])
            keep = sorted(enumerate(masses), key=lambda pair:-pair[1])[:2]
            cutoff = .02*sum(v for _,v in keep)
            keep = [(i,v) for i,v in keep if v>=cutoff]
            self.assertEqual([i for i,_ in frame], [i for i,_ in keep])
            for (_,actual),(_,expected) in zip(frame, keep):
                self.assertAlmostEqual(actual,expected/sum(v for _,v in keep),places=6)
        for binary in (True,False):
            full = _native._full_gmm_bytes(model,binary)
            extractor = _native._IvectorExtractor.initialize(full,3)
            self.assertEqual(_native._IvectorExtractor.read(extractor.bytes(binary)).bytes(True), extractor.bytes(True))

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN"), "requires upstream Kaldi reference executables")
    def test_upstream_ubm_training_and_extractor_statistics(self):
        from kaldi_rust import ivector_cli
        from kaldi_rust.posterior_cli import encode
        import math
        import re
        reference = Path(os.environ["KALDI_RUST_NATIVE_BIN"])
        def compare_command(name, function, args):
            out, ref = self.dir / ("ours-" + name), self.dir / ("ref-" + name)
            self.run_tool(function, *args, out)
            subprocess.run([reference/name, *args, ref], capture_output=True, check=True)
            return out, ref
        def parameters(path):
            model = _native._read_global_gmm(path.read_bytes())
            return [*model.weights, *(x for m in (model.means,model.variances) for row in m for x in row)]
        frames = [[math.sin(t*.7)+(-2 if t%2 else 2), math.cos(t*.4)+t%3] for t in range(180)]
        self.feats.write_bytes(b"u " + _native._encode_feature_matrix(frames, False, False, 1))
        models = compare_command("gmm-global-init-from-feats", gmm.gmm_global_init_from_feats,
                                 ["--num-gauss=4","--num-gauss-init=2","--num-iters=4","--num-threads=2",
                                  "--min-gaussian-occupancy=0","--num-frames=150",self.ark])
        for a,b in zip(*map(parameters, models), strict=True):
            self.assertAlmostEqual(a,b,delta=3e-5)
        full, _ = compare_command("gmm-global-to-fgmm", ivector_cli.gmm_global_to_fgmm, [models[0]])
        ours, ref = compare_command("ivector-extractor-init", ivector_cli.ivector_extractor_init,
                                    ["--ivector-dim=3","--use-weights=false",full])
        # A fresh random projection depends on the platform C library. Score
        # the same initialized extractor when comparing sufficient statistics.
        self.assertTrue(_native._IvectorExtractor.read(ours.read_bytes()).bytes(False))
        post = self.dir / "post.ark"
        model = _native._read_global_gmm(models[0].read_bytes())
        mat = _native._encode_feature_matrix(frames,False,False,1)
        post.write_bytes(b"u " + encode(_native._ubm_posteriors(model,mat,3,.025)))
        acc, ref_acc = compare_command("ivector-extractor-acc-stats", ivector_cli.ivector_extractor_acc_stats,
                                       [ref,self.ark,"ark:"+str(post)])
        def fields(obj):
            return [float(v) for v in obj.decode().split() if re.fullmatch(r"[-+\deE.]+", v)]
        for x,y in zip(fields(_native._IvectorStats.read(acc.read_bytes()).bytes(False)),
                       fields(_native._IvectorStats.read(ref_acc.read_bytes()).bytes(False)), strict=True):
            self.assertAlmostEqual(x,y,delta=max(1e-6,abs(y)*1e-6))
        speaker = self.dir / "speaker"
        speaker.write_text("spk u v\n")
        self.feats.write_bytes(b"u " + mat + b"v " + mat)
        splice = self.dir / "splice.conf"
        splice.write_text("--left-context=0\n--right-context=0\n")
        cmvn = self.dir / "cmvn.conf"
        cmvn.write_text("--norm-means=true\n")
        transform = self.dir / "transform.mat"
        transform.write_text("[ 1 0\n 0 1 ]\n")
        options = [f"--ivector-extractor={ref}", f"--diag-ubm={models[0]}",
                   f"--lda-matrix={transform}", f"--splice-config={splice}",
                   f"--global-cmvn-stats={self.global_stats}", f"--cmvn-config={cmvn}", "--num-gselect=3",
                   f"ark:{speaker}", self.ark]
        output = "ark:" + str(self.dir / "vectors.ark")
        oracle = "ark:" + str(self.dir / "reference-vectors.ark")
        self.run_tool(ivector_cli.ivector_extract_online2, *options, output)
        command = subprocess.run([reference/"ivector-extract-online2", *options, oracle], capture_output=True)
        self.assertEqual(command.returncode, 0, command.stderr.decode(errors="replace"))
        for (key, matrix), (ref_key, ref_matrix) in zip(iter_matrices(output), iter_matrices(oracle), strict=True):
            self.assertEqual(key, ref_key)
            for row, ref_row in zip(matrix, ref_matrix, strict=True):
                for x, expected in zip(row, ref_row, strict=True):
                    self.assertAlmostEqual(x, expected, delta=3e-5)
