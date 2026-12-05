import sys
import types
from types import SimpleNamespace
import weakref

import pytest

from kaldi_rust.codeswitch import _acoustics

np = pytest.importorskip('numpy')


class _Tracked(np.ndarray):
    pass


class _NoRateDict(dict):
    def __getitem__(self, key):
        assert key != 'sample_frequency'
        return super().__getitem__(key)

    def get(self, key, default=None):
        assert key != 'sample_frequency'
        return super().get(key, default)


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


def _run(monkeypatch, specs, *, retain_features=False):
    kalpy = types.ModuleType('kalpy')
    kalpy.__path__ = []
    utterance = types.ModuleType('kalpy.utterance')
    utterance.Utterance = lambda _seg, _txt: SimpleNamespace(
        generate_features=lambda arch: arch._bank.generate()
    )
    kalpy.utterance = utterance
    monkeypatch.setitem(sys.modules, 'kalpy', kalpy)
    monkeypatch.setitem(sys.modules, 'kalpy.utterance', utterance)

    events, refs, alive_on_gen = [], {}, []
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


def test_homogeneous_ignores_sample_rate_and_validates_lengths(monkeypatch):
    unsnipped = [
        ('ko', _rows(5), _NoRateDict(frame_shift=10, snip_edges=False, frame_length=25)),
        ('es', _rows(5, 10.0), _NoRateDict(frame_shift=10, snip_edges=False, frame_length=20)),
    ]
    raw, step, features, _, events, _, _ = _run(monkeypatch, unsnipped, retain_features=True)
    assert step == 0.01
    assert events == [('gen', 'ko'), ('score', 'ko'), ('gen', 'es'), ('score', 'es')]
    assert np.array_equal(features['es'][:, 0], [10, 11, 12, 13, 14])
    assert np.array_equal(raw[:, 0], [1, 11, 21, 31, 41])

    snipped = [
        ('en', _rows(4), _NoRateDict(frame_shift=10, snip_edges=True, frame_length=25)),
        ('fr', _rows(4, 20.0), _NoRateDict(frame_shift=10, snip_edges=True, frame_length=25)),
    ]
    raw_s, step_s, features_s, _, _, _, _ = _run(monkeypatch, snipped)
    assert step_s == 0.01
    assert features_s == {}
    assert np.array_equal(raw_s[:, 1], [202, 212, 222, 232])

    with pytest.raises(ValueError, match='same frame grid'):
        _run(monkeypatch, [
            ('ko', _rows(5), _NoRateDict(frame_shift=10, snip_edges=False)),
            ('es', _rows(4), _NoRateDict(frame_shift=10, snip_edges=False)),
        ])


def test_mixed_effective_clock_at_11025_hz(monkeypatch):
    specs = [
        ('ko', _rows(100), _opts(False, shift=10, rate=11025)),
        ('en', _rows(98), _opts(True, shift=10, length=25, rate=11025)),
    ]
    _, step, _, banks, _, _, _ = _run(monkeypatch, specs)
    assert step == pytest.approx(110 / 11025)
    assert step != 0.01
    assert np.array_equal(banks['en'].scored_rows[0][:, 0], [0, *range(98), 97])


@pytest.mark.parametrize(
    'specs',
    [
        [],
        [('ko', _rows(6), _opts(False, shift=10)), ('en', _rows(6), _opts(False, shift=15))],
        [('ko', _rows(6), _opts(False, rate=16000)), ('en', _rows(4), _opts(True, rate=8000))],
        [('ko', _rows(6), _opts(False, rate=None)), ('en', _rows(4), _opts(True, rate=16000))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(4), _opts(True, length=None))],
        [('en', _rows(4), _opts(True, length=25)), ('fr', _rows(4), _opts(True, length=20))],
        [('ko', _rows(0), _opts(False)), ('en', _rows(4), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(0), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(3), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(5), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('es', _rows(5), _opts(False)), ('en', _rows(4), _opts(True))],
        [('ko', _rows(6), _opts(False)), ('en', _rows(4), _opts(True, length=20)), ('fr', _rows(5), _opts(True, length=20))],
        [('ko', _rows(6), _opts(False, shift=0.05)), ('en', _rows(4), _opts(True, shift=0.05))],
    ],
)
def test_validation_errors(monkeypatch, specs):
    with pytest.raises(ValueError):
        _run(monkeypatch, specs)
