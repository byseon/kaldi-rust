import math
from pathlib import Path
import tempfile
import unittest

from kaldi_rust import build_lexicon_fst
from test_fst_cli import states


class LexiconBuilder(unittest.TestCase):
    def test_new_word_and_phone_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            phones, words, lexicon = (base/x for x in ("phones","words","lexicon"))
            phones.write_text("<eps> 0\nP 7\nA 11\nSIL 15\n#1 16\n")
            words.write_text("<eps> 0\n한글 27\nOPEN 40\n")
            lexicon.write_text("한글 0.25 P A\nOPEN 1 A\n")
            graph = states(build_lexicon_fst(lexicon, phones, words))
            self.assertEqual(len(graph), 2)
            self.assertEqual(graph[0][0], 0.)
            first = graph[0][1]
            self.assertEqual([(a[0],a[1],a[3]) for a in first], [(7,27,1),(11,40,0)])
            self.assertAlmostEqual(first[0][2], -math.log(.25), places=6)
            self.assertEqual(graph[1], (math.inf,[(11,0,0.,0)]))
            with self.assertRaisesRegex(ValueError, "unknown lexicon symbol"):
                build_lexicon_fst(lexicon, phones, words, silence_phone="missing", silence_probability=.3)
            costs = states(build_lexicon_fst(lexicon, phones, words, silence_phone="SIL",
                                             silence_probability=.3, silence_disambiguation="#1"))
            self.assertAlmostEqual(costs[0][1][0][2], -math.log(.7), places=6)
            self.assertAlmostEqual(costs[0][1][1][2], -math.log(.3), places=6)
            self.assertEqual(costs[2][1], [(15,0,0.,3)])
            self.assertEqual(costs[3][1], [(16,0,0.,1)])
