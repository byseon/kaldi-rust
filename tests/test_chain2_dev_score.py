import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaldi_rust import _native
from test_const_arpa_cli import compile_arpa
from test_train_graph import fst_bytes


class Chain2DevScore(unittest.TestCase):
    def test_recipe_scales_reference_filter_and_restart(self):
        script = Path(__file__).resolve().parents[1] / "tools/score_chain2_dev.py"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = root / "data/lang_test_tgsmall"
            new = root / "data/lang_test_tglarge"
            dev = root / "data/dev_clean_2_hires"
            decode = root / "training-cpu"
            for path in (old, new, dev, decode):
                path.mkdir(parents=True)
            for lang in (old, new):
                (lang / "words.txt").write_text("<eps> 0\n<s> 1\n</s> 2\nA 4\nB 5\n<UNK> 7\n")
            (dev / "text").write_text("utt A <NOISE>\n")
            (decode / "dev.words.int").write_text("utt 4\n")
            (old / "G.fst").write_bytes(fst_bytes([(0., [(4, 4, 0., 0), (5, 5, 0., 0)])]))
            compile_arpa(dest=new / "G.carpa").check_returncode()

            # After production's post-decode acoustic scale of 10, word A wins
            # at LM weight 7 and word B wins at 17.
            lattice = _native.KaldiLattice.from_parts(0, [
                (None, [(1, 4, 1., 0., [1]), (1, 5, 0., 1.5, [1])]), ((0., 0., []), [])])
            with gzip.open(decode / "dev.lat.gz", "wb") as archive:
                archive.write(b"utt " + lattice.bytes())
            (decode / "final.mdl").write_bytes(b"fixture")
            def sha(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()
            (decode / "decode-inputs.json").write_text(json.dumps(
                {str(path): sha(path) for path in (old / "words.txt", dev / "text")}))
            (decode / "result.json").write_text(json.dumps({"model_sha256": sha(decode / "final.mdl")}))
            command = [sys.executable, str(script), "--recipe", str(root), "--decode-dir", str(decode)]
            def run():
                return subprocess.run(command, capture_output=True, text=True)
            run().check_returncode()
            out = decode / "canonical-scoring"
            result = json.loads((out / "result.json").read_text())
            self.assertEqual(result["direct"]["deletions"], 1)
            self.assertEqual(result["tgsmall"]["best"]["errors"], 0)
            self.assertEqual(len(result["tglarge"]["grid"]), 33)
            with gzip.open(out / "tglarge/lat.1.gz", "rt") as archive:
                costs = [field.split(",")[:2] for line in archive for field in line.split() if "," in field]
            self.assertTrue(costs)
            for graph, acoustic in costs:
                self.assertEqual((graph, acoustic), (f"{float(graph):.6g}", f"{float(acoustic):.6g}"))
            self.assertEqual((out / "tgsmall/scoring/7.0.0.tra").read_text(), "utt 4\n")
            changed = out / "tgsmall/scoring/17.0.0.tra"
            self.assertEqual(changed.read_text(), "utt 5\n")
            self.assertIn("Verified scoring inputs and outputs", run().stdout)
            changed.write_text("truncated\n")
            run().check_returncode()
            self.assertEqual(changed.read_text(), "utt 5\n")
            (decode / "final.mdl").write_bytes(b"different")
            self.assertIn("acoustic model changed", run().stderr)
