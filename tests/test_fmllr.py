import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from kaldi_rust import _native
from kaldi_rust.feature_cli import iter_matrices
from kaldi_rust.fmllr_cli import _estimate


class FmllrTest(unittest.TestCase):
    def test_analytic_gaussian_and_minimum_count(self):
        topo = """<Topology> <TopologyEntry> <ForPhones> 1 </ForPhones>
        <State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State>
        <State> 1 </State> </TopologyEntry> </Topology>"""
        binary, _ = _native.initialize_mono(topo, 2)
        model = _native._AlignmentModel(binary, 0., 0.)
        # The initializer uses a unit Gaussian centered at (1,1). Observed
        # coordinates are independent, centered at (3,-1), with stddevs 2,4.
        points = [[x,y] for x in (1,5) for y in (-5,3)]
        feats = _native._encode_feature_matrix(points, False, False, 1)
        post = [[(1,.25),(2,.75)] for _ in points]
        identity = [[1.,0.,0.],[0.,1.,0.]]
        for mode, expected in (("diag", [[.5,0.,-.5],[0.,.25,1.25]]),
                               ("offset", [[1.,0.,-2.],[0.,1.,2.]]),
                               ("none", identity)):
            with self.subTest(mode=mode):
                stats = _native._FmllrStats(2, mode)
                self.assertFalse(stats.accumulate(model, feats, post[:-1]))
                self.assertTrue(stats.accumulate(model, feats, post))
                rows, gain, count = stats.estimate(0., 40)
                self.assertEqual(count, 4.)
                self.assertEqual(rows, expected)
                self.assertGreaterEqual(gain, 0.)
                self.assertEqual(stats.estimate(4., 40), (identity, 0., 4.))
                gpost = _native._FmllrStats(2, mode)
                self.assertTrue(gpost.accumulate_gpost(model, feats, [[(0,[1.])] for _ in points]))
                self.assertEqual(gpost.estimate(0.,40), (rows,gain,count))
                with self.assertRaises(ValueError):
                    gpost.accumulate_gpost(model, feats, [[], [], [], [(0, [1., 2.])]])
                self.assertEqual(gpost.estimate(0.,40), (rows,gain,count))

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires the complete upstream Mini LibriSpeech tri3b recipe")
    def test_real_recipe_speaker_and_utterance_transforms(self):
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        exp = s5/"exp/tri2b_ali_train_clean_5"
        q = lambda x: shlex.quote(str(x))
        def exe(name):
            return q(native/name)
        def run(command, *args):
            subprocess.run([native/command, *args], cwd=s5, capture_output=True, check=True)
        def compare(w, args, tolerance):
            run("gmm-est-fmllr", *args, f"ark:{w}/native")
            self.assertEqual(_estimate([*args, f"ark:{w}/rust"]), 0)
            reference = dict(iter_matrices(f"ark:{w}/native"))
            actual = dict(iter_matrices(f"ark:{w}/rust"))
            self.assertEqual(set(actual), set(reference))
            diffs = [abs(a-b) for k in reference for left,right in zip(actual[k],reference[k],strict=True)
                     for a,b in zip(left,right,strict=True)]
            self.assertLessEqual(max(diffs), tolerance)
            return len(actual)

        with tempfile.TemporaryDirectory() as folder:
            w = Path(folder)
            total = 0
            for j in range(1, 6):
                data = s5/f"data/train_clean_5/split5/{j}"
                scp = q("scp:"+str(data/"feats.scp"))
                feats = (f"ark,s,cs:{exe('apply-cmvn')} --utt2spk={q('ark:'+str(data/'utt2spk'))} "
                         f"{q('scp:'+str(data/'cmvn.scp'))} {scp} ark:- | {exe('splice-feats')} "
                         f"--left-context=3 --right-context=3 ark:- ark:- | {exe('transform-feats')} "
                         f"{q(exp/'final.mat')} ark:- ark:- |")
                post = (f"ark:{exe('ali-to-post')} {q('ark:gunzip -c '+q(exp/f'ali.{j}.gz')+' |')} ark:- | "
                        f"{exe('weight-silence-post')} 0.0 1:2:3:4:5:6:7:8:9:10 {q(exp/'final.mdl')} ark:- ark:- |")
                args = [f"--spk2utt=ark:{data}/spk2utt", str(exp/"final.mdl"), feats, post]
                total += compare(w, args, 3e-6)
                if j == 1:
                    sample = w/"sample.scp"
                    sample.write_text("\n".join((data/"feats.scp").read_text().splitlines()[:3])+"\n")
                    run("copy-feats", feats.replace(scp,q("scp:"+str(sample))), f"ark:{w}/feats")
                    run("copy-post", post, f"ark:{w}/post")
                    for mode in ("full", "diag", "offset", "none"):
                        args = [f"--fmllr-update-type={mode}", "--fmllr-min-count=50", str(exp/"final.mdl"),
                                f"ark:{w}/feats", f"ark:{w}/post"]
                        self.assertEqual(compare(w, args, 4e-6), 3)
            self.assertEqual(total, len((s5/"data/train_clean_5/spk2utt").read_text().splitlines()))
