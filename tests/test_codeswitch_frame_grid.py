import sys
import types
from types import SimpleNamespace
import weakref

import pytest

from kaldi_rust.codeswitch import _acoustics

np = pytest.importorskip('numpy')


class _Tracked(np.ndarray):
    pass


class _FakeBank:
    def __init__(self, lang, rows, options, events, refs, alive_on_gen):
        self.lang = lang
        self._rows = np.asarray(rows, dtype=np.float64)
        self.archive = SimpleNamespace(mfcc_options=options, _bank=self)
        self.events = events
        self.refs = refs
        self.alive_on_gen = alive_on_gen
        self.scored_rows = []
        self.hmm = self

    def generate(self):
        self.alive_on_gen.append([k for k, ref in self.refs.items() if ref() is not None])
        self.events.append(('gen', self.lang))
        arr = np.array(self._rows, dtype=np.float64, copy=True).view(_Tracked)
        self.refs[self.lang] = weakref.ref(arr)
        return SimpleNamespace(numpy=lambda: arr)

    def scores(self, features, pdfs):
        self.events.append(('score', self.lang))
        self.scored_rows.append(np.asarray(features, dtype=np.float64))
        return [[row[0] * 10.0 + pdf for pdf in pdfs] for row in features]


def _run(monkeypatch, specs, *, retain_features=False, events=None):
    kalpy = types.ModuleType('kalpy')
    kalpy.__path__ = []
    utterance = types.ModuleType('kalpy.utterance')
    utterance.Utterance = lambda _seg, _txt: SimpleNamespace(
        generate_features=lambda arch: arch._bank.generate()
    )
    kalpy.utterance = utterance
    monkeypatch.setitem(sys.modules, 'kalpy', kalpy)
    monkeypatch.setitem(sys.modules, 'kalpy.utterance', utterance)

    events = [] if events is None else events
    refs, alive_on_gen = {}, []
    banks = {}
    columns = {}
    for col, (lang, rows, options) in enumerate(specs):
        banks[lang] = _FakeBank(lang, rows, options, events, refs, alive_on_gen)
        columns[lang, col + 1] = col
    raw, step, features = _acoustics('seg.wav', SimpleNamespace(columns=columns), banks,
                                     retain_features=retain_features)
    return raw, step, features, banks, events, refs, alive_on_gen


def _rows(count, offset=0.0):
    return (np.arange(count, dtype=np.float64) + offset).reshape(count, 1)


def _opts(snip, *, shift=10, length=25, rate=16000):
    return {k: v for k, v in (
        ('frame_shift', shift), ('snip_edges', snip),
        ('frame_length', length), ('sample_frequency', rate),
    ) if v is not None}


def test_mixed_clock_order_streaming_and_alignment(monkeypatch):
    specs = [
        ('en', _rows(4), _opts(True)),
        ('ko', _rows(6), _opts(False)),
        ('fr', _rows(4, 10.0), _opts(True)),
    ]
    raw, step, features, _, events, refs, alive_on_gen = _run(monkeypatch, specs)

    assert events == [
        ('gen', 'ko'), ('score', 'ko'),
        ('gen', 'en'), ('score', 'en'),
        ('gen', 'fr'), ('score', 'fr'),
    ]
    assert alive_on_gen == [[], [], []]
    assert all(ref() is None for ref in refs.values())
    assert features == {}
    assert step == pytest.approx(160 / 16000)
    assert np.array_equal(raw[:, 0], [1, 1, 11, 21, 31, 31])
    assert np.array_equal(raw[:, 1], [2, 12, 22, 32, 42, 52])
    assert np.array_equal(raw[:, 2], [103, 103, 113, 123, 133, 133])


@pytest.mark.parametrize(
    ('frame_length', 'snipped_count', 'expected'),
    [
        (20, 5, [0, 0, 1, 2, 3, 4]),       # exact half-hop tie (window=320) -> lower index
        (20, 4, [0, 0, 1, 2, 3, 3]),       # rounding scatter at lower valid count + trailing clamp
        (19.95, 5, [0, 1, 2, 3, 4, 4]),    # window=319 -> strictly closer to upper index
    ],
)
def test_edge_choice_tie_breaking_and_scatter(monkeypatch, frame_length, snipped_count, expected):
    specs = [
        ('ko', _rows(6), _opts(False)),
        ('en', _rows(snipped_count), _opts(True, length=frame_length)),
    ]
    _, _, _, banks, _, _, _ = _run(monkeypatch, specs)
    assert np.array_equal(banks['en'].scored_rows[0][:, 0], expected)


def test_retain_features_matches_scored_rows(monkeypatch):
    en_rows = np.column_stack([np.arange(4, dtype=np.float64), np.arange(4, dtype=np.float64) + 0.5])
    ko_rows = np.column_stack([np.arange(6, dtype=np.float64) + 10.0, np.arange(6, dtype=np.float64) + 10.5])
    specs = [('en', en_rows, _opts(True)), ('ko', ko_rows, _opts(False))]
    raw, _, features, banks, _, refs, _ = _run(monkeypatch, specs, retain_features=True)

    assert set(features) == {'en', 'ko'}
    assert np.array_equal(features['en'], banks['en'].scored_rows[0])
    assert np.array_equal(features['ko'], banks['ko'].scored_rows[0])
    assert np.array_equal(features['en'][:, 0], [0, 0, 1, 2, 3, 3])
    assert np.array_equal(raw[:, 0], features['en'][:, 0] * 10.0 + 1)
    assert refs['en']() is None


def test_homogeneous_missing_sample_rate_defaults_to_16k_and_validates_lengths(monkeypatch):
    unsnipped = [
        ('ko', _rows(5), _opts(False, length=25, rate=None)),
        ('es', _rows(5, 10.0), _opts(False, length=20, rate=None)),
    ]
    raw, step, features, _, events, _, _ = _run(monkeypatch, unsnipped, retain_features=True)
    assert step.hex() == (10 / 1000).hex()
    assert events == [('gen', 'ko'), ('score', 'ko'), ('gen', 'es'), ('score', 'es')]
    assert np.array_equal(features['es'][:, 0], [10, 11, 12, 13, 14])
    assert np.array_equal(raw[:, 0], [1, 11, 21, 31, 41])

    snipped = [
        ('en', _rows(4), _opts(True, length=25, rate=None)),
        ('fr', _rows(4, 20.0), _opts(True, length=25, rate=16000)),
    ]
    raw_s, step_s, features_s, _, _, _, _ = _run(monkeypatch, snipped)
    assert step_s.hex() == (10 / 1000).hex()
    assert features_s == {}
    assert np.array_equal(raw_s[:, 1], [202, 212, 222, 232])

    with pytest.raises(ValueError, match='same frame grid'):
        _run(monkeypatch, [
            ('ko', _rows(5), _opts(False, length=None, rate=None)),
            ('es', _rows(4), _opts(False, length=None, rate=None)),
        ])


def test_effective_clock_uses_integer_16k_hop_for_fractional_shift(monkeypatch):
    # At 16000 Hz, 10.1 ms truncates to 161 samples (161/16000 = 0.0100625 s != 0.0101 s).
    hom_specs = [
        ('ko', _rows(5), _opts(False, shift=10.1, rate=None)),
        ('es', _rows(5, 10.0), _opts(False, shift=10.1, rate=16000)),
    ]
    _, hom_step, _, _, _, _, _ = _run(monkeypatch, hom_specs)
    assert hom_step == 161 / 16000
    assert hom_step != 10.1 / 1000

    mixed_specs = [
        ('ko', _rows(100), _opts(False, shift=10.1, rate=16000)),
        ('en', _rows(98), _opts(True, shift=10.1, length=25, rate=16000)),
    ]
    _, mixed_step, _, banks, _, _, _ = _run(monkeypatch, mixed_specs)
    assert mixed_step == 161 / 16000
    assert mixed_step != 10.1 / 1000
    assert np.array_equal(banks['en'].scored_rows[0][:, 0], [0, *range(98), 97])


@pytest.mark.parametrize(
    'specs',
    [
        [('ko', _rows(5), _opts(False, rate=11025))],
        [('ko', _rows(5), _opts(False, rate=11025)), ('es', _rows(5), _opts(False, rate=11025))],
        [('en', _rows(4), _opts(True, rate=8000)), ('fr', _rows(4), _opts(True, rate=8000))],
        [('ko', _rows(5), _opts(False, rate=None)), ('es', _rows(5), _opts(False, rate=22050))],
        [('ko', _rows(100), _opts(False, rate=11025)), ('en', _rows(98), _opts(True, rate=11025))],
        [('ko', _rows(6), _opts(False, rate=16000)), ('en', _rows(4), _opts(True, rate=8000))],
    ],
)
def test_rejects_non_16k_model_sample_frequency_early(monkeypatch, specs):
    events = []
    with pytest.raises(ValueError, match=r'sample_frequency.*16000.*WAV.*resampled'):
        _run(monkeypatch, specs, events=events)
    assert events == []


@pytest.mark.parametrize(
    'specs',
    [
        [],
        [('ko', _rows(6), _opts(False, shift=10)), ('en', _rows(6), _opts(False, shift=15))],
        [('ko', _rows(6), _opts(False, rate=16000)), ('en', _rows(4), _opts(True, rate=8000))],
        [('ko', _rows(6), _opts(False, rate=None)), ('en', _rows(4), _opts(True, rate=16000))],
        [('ko', _rows(6), _opts(False, rate=None)), ('en', _rows(4), _opts(True, rate=None))],
        [('ko', _rows(6), _opts(False, rate=0))],
        [('ko', _rows(6), _opts(False, rate=True))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(4), _opts(True, length=None))],
        [('en', _rows(4), _opts(True, length=25)), ('fr', _rows(4), _opts(True, length=20))],
        [('ko', _rows(0), _opts(False)), ('en', _rows(4), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(0), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(3), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(5), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('es', _rows(5), _opts(False)), ('en', _rows(4), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(4), _opts(True, length=20)), ('fr', _rows(5), _opts(True, length=20))],
        [('ko', _rows(6), _opts(False, shift=0.05))],
        [('ko', _rows(6), _opts(False, shift=0.05)), ('en', _rows(4), _opts(True, shift=0.05))],
    ],
)
def test_validation_errors(monkeypatch, specs):
    with pytest.raises(ValueError):
        _run(monkeypatch, specs)


def test_trim_cmvn_uses_padded_activity_for_stats_and_decodes_full_wave(monkeypatch):
    segment = SimpleNamespace(wave=np.zeros(16000, dtype=np.float32))
    segment.wave[3200:4800] = 0.25
    segment.wave[8000:9600] = -0.5
    original = segment.wave.copy()
    stats = object()

    def extract(wave, *, compress):
        assert not compress
        np.testing.assert_array_equal(wave, original[2880:9920] * 32768)
        return 'mfccs'

    def compute(inputs):
        assert inputs == ['mfccs']
        return stats

    class Utterance:
        def __init__(self, source, text):
            assert source is segment

        def generate_features(self, archive, *, cmvn):
            assert cmvn is stats
            return archive._bank.generate()

    monkeypatch.setitem(sys.modules, 'kalpy.utterance', SimpleNamespace(Utterance=Utterance))
    computer = SimpleNamespace(compute_cmvn_from_features=compute)
    monkeypatch.setitem(sys.modules, 'kalpy.feat.cmvn', SimpleNamespace(CmvnComputer=lambda: computer))
    bank = _FakeBank('en', _rows(100), _opts(False), [], {}, [])
    bank.archive.mfcc_computer = SimpleNamespace(compute_mfccs_for_export=extract)
    graph = SimpleNamespace(columns={('en', 1): 0})
    raw, shift, _ = _acoustics(segment, graph, {'en': bank}, retain_features=False, trim_cmvn=True)
    assert len(raw) == 100
    assert shift == pytest.approx(0.01)
    np.testing.assert_array_equal(segment.wave, original)


@pytest.mark.parametrize('wave', [
    np.zeros(16000), np.full(16000, 0.001), np.ones(16000),
    np.pad(np.ones(100), 8000), np.array([]),
])
def test_trim_cmvn_fallback(wave):
    from kaldi_rust.codeswitch import _cmvn_wave

    assert _cmvn_wave(wave) is None
