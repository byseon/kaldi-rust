"""Reference cases for the packaged Kaldi compute-gop command."""
import math
import sys
from unittest.mock import patch

import pytest

from kaldi_rust import _native
from kaldi_rust.gop_cli import compute_gop
from kaldi_rust.posterior_cli import iter_posteriors
from kaldi_rust.vector_tools_cli import _float_vector
from kaldi_rust.feature_cli import _objects


@pytest.fixture
def example(tmp_path):
    topology = """<Topology> <TopologyEntry> <ForPhones> 1 2 </ForPhones>
    <State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State>
    <State> 1 </State> </TopologyEntry> </Topology>"""
    model, _ = _native.initialize_mono(topology, 2, binary=True)
    (tmp_path / 'model').write_bytes(model)
    (tmp_path / 'map').write_text('1 1\n2 2\n')
    (tmp_path / 'ali').write_text('sample 1 2 2 4\n')
    (tmp_path / 'phones').write_text('sample 1 1 1 2\n')
    return tmp_path


@pytest.mark.parametrize('log_input', [False, True])
def test_gop_matches_native_features_and_repeated_phones(example, log_input):
    rows = [[.2, .8], [.5, .5], [.7, .3], [.25, .75]]
    if log_input:
        rows = [[math.log(x) for x in row] for row in rows]
    matrix = '\n'.join(' '.join(map(str, row)) for row in rows)
    (example / 'mat').write_text(f'no_alignment [ 0 0 ]\nsample [\n{matrix} ]\n')
    args = ['compute-gop', f'--phone-map={example}/map', f'--log-applied={str(log_input).lower()}',
            str(example / 'model'), f'ark:{example}/ali', f'ark:{example}/phones', f'ark:{example}/mat',
            f'ark,scp:{example}/scores,{example}/scores.scp', f'ark:{example}/features']
    with patch.object(sys, 'argv', args):
        assert compute_gop() == 0
    (key, post), = iter_posteriors(f'scp:{example}/scores.scp')
    assert key == 'sample'
    assert [p for [(p, _)] in post] == [1, 1, 2]
    assert [g for [(_, g)] in post] == pytest.approx([-math.log(2), 0., 0.], abs=2e-6)
    vectors = [(k, v.values()) for k, v in _objects(f'ark:{example}/features', _float_vector)]
    assert [k for k, _ in vectors] == ['sample.0', 'sample.1', 'sample.2']
    assert vectors[0][1] == pytest.approx([1, -10, -1.15129255, -.45814537, 8.84870745, 0, -.69314718], abs=2e-6)


def test_native_map_merge_and_skip(example):
    tm = _native.TransitionModel((example / 'model').read_bytes())
    merged = _native._GopComputer(tm, {1: 1, 2: 1}, [0], False)
    post, features = merged.compute([[.2, .8]], [2], [(2, 1)])
    assert post == [[(1, 0.)]]
    assert features[0] == pytest.approx([1, -10, 0., 10., 0.], abs=1e-6)
    skip = _native._GopComputer(tm, {1: 1, 2: 2}, [0, 2], False)
    post, features = skip.compute([[.2, .8], [.1, .9]], [1, 2], [(1, 1), (2, 1)])
    assert post == [[(1, 0.)]]
    assert len(features) == 1
