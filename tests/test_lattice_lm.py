import math
import unittest

from kaldi_rust import _native
from test_train_graph import fst_bytes


def paths(lat):
    start, states = lat.parts()
    result = []
    def visit(s, words, tids, graph, acoustic):
        final, arcs = states[s]
        if final is not None:
            g,a,ids = final
            result.append((tuple(words), tuple(tids+ids), round(graph+g,5), round(acoustic+a,5)))
        for d,w,g,a,ids in arcs:
            visit(d, words+([w] if w else []), tids+ids, graph+g, acoustic+a)
    visit(start, [], [], 0., 0.)
    return sorted(result)


class LatticeLmTest(unittest.TestCase):
    def test_phi_explicit_match_recursive_failure_and_propagated_final(self):
        inf = math.inf
        # History 0 knows "11" explicitly. 12 backs off twice before matching.
        lm = fst_bytes([(inf, [(11,11,1.,1), (99,0,2.,2)]),
                        (inf, [(99,0,.5,3)]),
                        (inf, [(99,0,3.,3)]),
                        (4., [(11,11,40.,3), (12,12,5.,3)])])
        scorer = _native._LatticeComposeFst(lm, 99)
        lat = _native.KaldiLattice.from_parts(0,[
            (None, [(1,11,1.,2.,[3,5]), (1,12,.5,3.,[1,8]), (1,13,0.,0.,[4,6])]),
            ((0.,0.,[]), [])])
        out = scorer.compose(lat, True)
        self.assertEqual(paths(out), [((11,),(3,5),6.5,2.), ((12,),(1,8),14.5,3.)])
        self.assertEqual(paths(scorer.compose(lat, False)), paths(out))
        star = _native._LatticeComposeFst(fst_bytes([(0., [(11,11,1.,0), (99,99,2.,0)])]), -1, 99)
        self.assertEqual([p[0] for p in paths(star.compose(lat,True))], [(11,), (12,), (13,)])

    def test_sequence_filter_and_signed_lm_determinization(self):
        inf=math.inf
        lat = _native.KaldiLattice.from_parts(0,[(None,[(1,0,.2,1.,[1])]),
                                                (None,[(2,7,.8,2.,[2,3])]), ((0.,0.,[]),[])])
        lm = fst_bytes([(inf,[(0,0,.3,1)]),(inf,[(7,7,2.,2),(7,7,3.,2)]),((0.),[])])
        scorer = _native._LatticeComposeFst(lm)
        self.assertEqual(paths(scorer.compose(lat,True)),
                         [((7,),(1,2,3),3.3,3.), ((7,),(1,2,3),4.3,3.)])
        self.assertEqual(paths(scorer.lm_rescore(lat,-1.)), [((7,),(1,2,3),-1.3,3.)])
        self.assertEqual(paths(scorer.lm_rescore(lat,1.)), [((7,),(1,2,3),3.3,3.)])

    def test_start_end_phones_and_factored_transition_weights(self):
        topo = """<Topology> <TopologyEntry> <ForPhones> 1 2 </ForPhones>
        <State> 0 <PdfClass> 0 <Transition> 0 0.75 <Transition> 1 0.25 </State>
        <State> 1 </State> </TopologyEntry> </Topology>"""
        model,_ = _native.initialize_mono(topo,2)
        t = _native._LatticeTransitions(model,1.,.5)
        lat = _native.KaldiLattice.from_parts(0,[(None,[(1,7,1.,2.,[2,1,4])]), ((3.,4.,[3]),[])])
        self.assertEqual(paths(t.phones(lat,True)), [((1,2),(2,1,4,3),4.,6.)])
        self.assertEqual(paths(t.phones(lat,False)), [((7,),(1,2),4.,6.)])
        expected = 4.-math.log(.25)-math.log(.75)
        self.assertEqual(paths(t.add_probs(lat)), [((7,),(2,1,4,3),round(expected,5),6.)])
