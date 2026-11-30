"""Scale, combine, and project Kaldi frame posterior tables."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust.posterior_cli import encode


class PosteriorToolsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def command(self, name, *args, data=b"", status=0):
        code = f"from kaldi_rust.posterior_tools_cli import {name}; raise SystemExit({name}())"
        res = subprocess.run([sys.executable, "-c", code, "--print-args=false", *args],
                             cwd=self.root, input=data, capture_output=True)
        self.assertEqual(res.returncode, status, res.stderr)
        return res.stdout

    def test_scale_by_utterance_or_frame_and_sum_weights(self):
        post = b"a [ 3 0.25 4 0.75 ] [ 8 -0.5 ] [ 7 0.5 ] \nb [ ] \n"
        (self.root / "scale").write_text("a -2\n")
        result = self.command("scale_post", "ark:-", "ark:scale", "ark:-", data=post)
        self.assertEqual(result, b"a " + encode([[(3, -.5), (4, -1.5)], [(8, 1)], [(7, -1)]]))
        self.assertEqual(self.command("copy_post", "--scale=0", "ark:-", "ark,t:-", data=post),
                         b"a [ ] [ ] [ ] \nb [ ] \n")
        self.assertEqual(self.command("post_to_weights", "ark:-", "ark,t:-", data=post),
                         b"a  [ 1 -0.5 0.5 ]\nb  [ 0 ]\n")
        (self.root / "weight").write_bytes(b"a [ 2 0 ]\n")
        self.assertEqual(self.command("weight_post", "ark:-", "ark:weight", "ark,t:-", data=post),
                         b"a [ 3 0.5 4 1.5 ] [ ] [ ] \n")
        self.command("weight_post", "--length-tolerance=0", "ark:-", "ark:weight", "ark:-",
                     data=post, status=1)

    def test_mixed_and_disjoint_sparse_frames(self):
        first = b"u [ 7 2 7 1 4 0 ] [ 3 1 ] \nv [ ] \nmissing [ ]\n"
        (self.root / "second").write_bytes(b"v [ ] [ ] \nu [ 7 3 2 1 ] [ 5 2 ]\n")
        self.assertEqual(self.command("sum_post", "--scale2=-1", "--zero-if-disjoint",
                                      "ark:-", "ark:second", "ark,t:-", data=first),
                         b"u [ 2 -1 ] [ ] \n")
        self.assertEqual(self.command("sum_post", "--merge=false", "ark:-", "ark:second", "ark,t:-",
                                      data=first),
                         b"u [ 2 1 4 0 7 1 7 2 7 3 ] [ 3 1 5 2 ] \n")

    def test_phones_sharing_pdf_and_zero_count_prior(self):
        (self.root / "mdl").write_text(
            "<TransitionModel> <Topology> <TopologyEntry> <ForPhones> 1 2 </ForPhones> "
            "<State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State> "
            "<State> 1 </State> </TopologyEntry> </Topology> <Triples> 2 1 0 0 2 0 0 "
            "</Triples> <LogProbs> [ 0 -0.69 -0.69 -0.69 -0.69 ] </LogProbs> </TransitionModel>")
        post = b"utt [ 1 1 4 2 2 -1 ] [ 3 1 4 -1 ]\n"
        self.assertEqual(self.command("post_to_pdf_post", "mdl", "ark:-", "ark,t:-", data=post),
                         b"utt [ 0 2 ] [ ] \n")
        self.assertEqual(self.command("post_to_phone_post", "mdl", "ark:-", "ark,t:-", data=post),
                         b"utt [ 2 2 ] [ ] \n")
        for counts, expected in [(b"[ 0 2 2 6 2 ]", b"u [ 1 0.3333333 2 0.6666667 ] \n"),
                                 (b"[ 0 0 0 0 0 ]", b"u [ 1 0.5 2 0.5 ] \n")]:
            (self.root / "counts").write_bytes(counts)
            self.assertEqual(self.command("post_to_phone_post", "--transition-id-counts=counts",
                                          "mdl", "ark:-", "ark,t:-", data=b"u [ 0 1 ]\n"), expected)
        self.command("post_to_phone_post", "mdl", "ark:-", "ark:-", data=b"u [ 6 1 ]\n", status=1)
