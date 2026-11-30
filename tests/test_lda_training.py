import math
import os
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile
import unittest

from kaldi_rust import _native, read_matrix
from kaldi_rust.feature_cli import _objects
from kaldi_rust.lda_training_cli import _acc, _estimate, _sum


def unpack_stats(data):
    def obj(tag):
        return data.index(tag) + len(tag)
    d = struct.unpack_from("<Bi", data, obj(b"<VECSIZE> "))[1]
    c = struct.unpack_from("<Bi", data, obj(b"<NUMCLASSES> "))[1]
    def values(tag, dims, count):
        return struct.unpack_from(f"<{count}f", data, obj(tag)+5*dims)
    count = values(b"<ZERO_ACCS> FV ", 1, c)
    first = values(b"<FIRST_ACCS> FM ", 2, c*d)
    triangle = values(b"<SECOND_ACCS> FP ", 1, d*(d+1)//2)
    within = [[triangle[max(i,j)*(max(i,j)+1)//2 + min(i,j)] for j in range(d)] for i in range(d)]
    return count, [first[i*d:(i+1)*d] for i in range(c)], within


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


class LdaTrainingTest(unittest.TestCase):
    def test_fractional_and_duplicate_transition_posteriors(self):
        topo = """<Topology> <TopologyEntry> <ForPhones> 1 2 3 </ForPhones>
        <State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State>
        <State> 1 </State> </TopologyEntry> </Topology>"""
        model, _ = _native.initialize_mono(topo, 2)
        points = []
        post = []
        for c, mu in enumerate(((0, 0), (1, 0), (0, 4))):
            for x, y in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                points.append([mu[0]+x, mu[1]+y])
                # Both transition IDs belong to the same pdf.
                post.append([(2*c+1, .25), (2*c+2, .75)])
        feats = _native._encode_feature_matrix(points, False, False, 1)
        acc = _native._LdaStats(model)
        self.assertFalse(acc.accumulate(feats, post[:-1]))
        self.assertTrue(acc.accumulate(feats, post))
        counts, _, within = unpack_stats(acc.bytes(True))
        self.assertEqual(counts, (4, 4, 4))
        self.assertEqual(within, [[12, 0], [0, 12]])
        for binary in (False, True):
            merged = _native._LdaStats()
            merged.merge_bytes(acc.bytes(binary))
            reduced, full = merged.estimate(1, True, False, 1.)
            self.assertEqual(reduced, full[:1])
            # Within covariance is I, so LDA axes must be orthonormal.
            self.assertAlmostEqual(dot(full[0][:2], full[0][:2]), 1., places=6)
            self.assertAlmostEqual(dot(full[0][:2], full[1][:2]), 0., places=6)
            for row in full:
                self.assertAlmostEqual(dot(row[:2], (1/3, 4/3))+row[2], 0., places=6)
        before = acc.bytes(True)
        with self.assertRaises(ValueError):
            acc.accumulate(feats, post[:-1]+[[(999, 1.)]])
        self.assertEqual(acc.bytes(True), before)

    @unittest.skipUnless(os.environ.get("KALDI_RUST_NATIVE_BIN") and os.environ.get("KALDI_RUST_MINI_LIBRISPEECH"),
                         "requires the complete upstream Mini LibriSpeech tri2b recipe")
    def test_native_recipe_pruning_projection_and_whitening(self):
        s5 = Path(os.environ["KALDI_RUST_MINI_LIBRISPEECH"]).resolve()
        native = Path(os.environ["KALDI_RUST_NATIVE_BIN"]).resolve()
        align = s5/"exp/tri1_ali_train_clean_5"
        model = str(align/"final.mdl")
        q = lambda x: shlex.quote(str(x))
        def exe(name):
            return q(native/name)
        def run(name, *args):
            return subprocess.run([native/name, *args], cwd=s5, capture_output=True, check=True)
        with tempfile.TemporaryDirectory() as folder:
            w = Path(folder)
            shards = []
            for j in range(1, 6):
                data = s5/f"data/train_clean_5/split5/{j}"
                cmvn = (f"{exe('apply-cmvn')} --utt2spk={q('ark:'+str(data/'utt2spk'))} "
                        f"{q('scp:'+str(data/'cmvn.scp'))} {q('scp:'+str(data/'feats.scp'))} ark:-")
                feat = f"ark,s,cs:{cmvn} | {exe('splice-feats')} --left-context=3 --right-context=3 ark:- ark:- |"
                src = q(f"ark:gunzip -c {q(align/f'ali.{j}.gz')} |")
                post = (f"ark,s,cs:{exe('ali-to-post')} {src} ark:- | {exe('weight-silence-post')} "
                        f"0.0 1:2:3:4:5:6:7:8:9:10 {q(model)} ark:- ark:- |")
                args = ["--rand-prune=4", model, feat, post]
                shard = w/f"{j}.acc"
                run("acc-lda", *args, w/"ref.acc")
                self.assertEqual(_acc([*args, str(shard)]), 0)
                self.assertEqual(shard.read_bytes(), (w/"ref.acc").read_bytes(), j)
                shards.append(str(shard))
                if j == 1:
                    # Use a compact archive for separate unpruned and feature-application checks.
                    scp = w/"sample.scp"
                    scp.write_text("\n".join((data/"feats.scp").read_text().splitlines()[:10])+"\n")
                    feat10 = feat.replace(q("scp:"+str(data/"feats.scp")), q("scp:"+str(scp)))
                    run("copy-feats", feat10, f"ark:{w}/sample.ark")
                    run("copy-post", post, f"ark:{w}/post.ark")
                    args = [model, f"ark:{w}/sample.ark", f"ark,s,cs:{w}/post.ark"]
                    run("acc-lda", *args, w/"ref.unpruned")
                    self.assertEqual(_acc([*args, str(w/"rust.unpruned")]), 0)
                    self.assertEqual((w/"ref.unpruned").read_bytes(), (w/"rust.unpruned").read_bytes())
            _sum([str(w/"pooled"), *shards])
            run("sum-lda-accs", w/"ref.pooled", *shards)
            self.assertEqual((w/"pooled").read_bytes(), (w/"ref.pooled").read_bytes())
            counts, first, scatter = unpack_stats((w/"pooled").read_bytes())
            n = sum(counts)
            self.assertEqual(n, 1498828)
            _estimate([f"--write-full-matrix={w}/full", "--dim=40", str(w/"matrix"), *shards])
            rust = read_matrix(w/"full")
            native_full = read_matrix(s5/"exp/tri2b/full.mat")
            signs = [1 if dot(a,b)>0 else -1 for a,b in zip(rust,native_full)]
            for i, (a, b) in enumerate(zip(rust, native_full)):
                self.assertLess(max(abs(x*signs[i]-y) for x,y in zip(a,b)), 1e-6)
            selected = read_matrix(w/"matrix")
            self.assertEqual(len(selected), 40)
            self.assertEqual(selected, rust[:40])
            # Project the pooled within-class covariance and the class means.
            # The former becomes identity, the latter is diagonal in LDA coordinates.
            within_rows = [[dot(r, col)/n for col in scatter] for r in selected]
            mean = [sum(col)/n for col in zip(*first)]
            class_means = [[dot(r,[x/c-m for x,m in zip(values,mean)]) for r in selected]
                           for c,values in zip(counts,first) if c]
            weights = [c/n for c in counts if c]
            projected = list(zip(*class_means))
            for i in range(40):
                scaled = [x*c for x,c in zip(projected[i],weights)]
                for j in range(i+1):
                    self.assertAlmostEqual(dot(within_rows[i], selected[j]), float(i==j), places=4)
                    if j < i:
                        self.assertAlmostEqual(dot(scaled, projected[j]), 0., places=4)
            run("transform-feats", w/"matrix", f"ark:{w}/sample.ark", f"ark:{w}/projected")
            run("transform-feats", s5/"exp/tri2b/0.mat", f"ark:{w}/sample.ark", f"ark:{w}/gold")
            for (u,x), (v,y) in zip(_objects(f"ark:{w}/projected"), _objects(f"ark:{w}/gold"), strict=True):
                self.assertEqual(u, v)
                actual = _native._decode_feature_matrix(x)
                expected = _native._decode_feature_matrix(y)
                self.assertEqual([[a*s for a,s in zip(frame,signs)] for frame in actual], expected)
