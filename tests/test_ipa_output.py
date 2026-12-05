"""Tests for optional IPA output formatting in JSON, TextGrid, Python API, and CLIs."""

from contextlib import contextmanager
import copy
import inspect
import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace
import unicodedata

import pytest

import kaldi_rust.codeswitch as codeswitch
import kaldi_rust.ipa as ipa_mod
import kaldi_rust.mfa_runtime as mfa_runtime
import kaldi_rust.multilingual_align as multilingual_align


def _stock_symbols(model_id):
    """Build a phones.txt-style symbol map representative of a real stock MFA bank."""
    phones = list(ipa_mod.MODEL_IPA_TABLES[model_id])
    if model_id == 'spanish_mfa':
        # Real MFA spanish_mfa phones.txt stores nasal vowels in NFD (a\u0303, etc.).
        phones = [
            unicodedata.normalize('NFD', phone) if phone in {'ã', 'ẽ', 'ĩ', 'õ', 'ũ'} else phone
            for phone in phones
        ]
    ordered = ['<eps>', 'sil', 'spn', *phones]
    return {symbol: idx for idx, symbol in enumerate(ordered)}


class _FakeBank:
    def __init__(self, path, symbols=None):
        self.path = path
        self.silence = 'sil'
        if symbols is not None:
            self.symbols = symbols

    def candidate(self, phones, prior=1.0, silence=False):
        return SimpleNamespace(phones=tuple(phones), ids=tuple(phones), prior=prior, silence=silence)


class _FakeRaw:
    def __init__(self, n_frames):
        self._rows = [[] for _ in range(n_frames)]

    def tolist(self):
        return list(self._rows)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, item):
        return self._rows[item]


class _FakeIntervalTier:
    def __init__(self, name, entries, min_t, max_t):
        self.name = name
        self.entries = list(entries)
        self.min_t = min_t
        self.max_t = max_t


class _FakeTextgrid:
    def __init__(self, min_t, max_t):
        self.min_t = min_t
        self.max_t = max_t
        self.tiers = []

    def addTier(self, tier):
        self.tiers.append(tier)

    def save(self, path, *, format='long_textgrid', includeBlankSpaces=True):
        payload = {
            'min': self.min_t,
            'max': self.max_t,
            'format': format,
            'includeBlankSpaces': includeBlankSpaces,
            'tiers': [
                {
                    'name': tier.name,
                    'min': tier.min_t,
                    'max': tier.max_t,
                    'entries': [[start, end, label] for start, end, label in tier.entries],
                }
                for tier in self.tiers
            ],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def _install_fake_praatio(monkeypatch):
    fake_textgrid = types.ModuleType('praatio.textgrid')
    fake_textgrid.Textgrid = _FakeTextgrid
    fake_textgrid.IntervalTier = _FakeIntervalTier
    fake_praatio = types.ModuleType('praatio')
    fake_praatio.textgrid = fake_textgrid
    monkeypatch.setitem(sys.modules, 'praatio', fake_praatio)
    monkeypatch.setitem(sys.modules, 'praatio.textgrid', fake_textgrid)


def _strip_ipa(result):
    stripped = copy.deepcopy(result)
    for word in stripped.get('words', ()):
        word.pop('phone_model', None)
        for phone in word.get('phones', ()):
            phone.pop('ipa', None)
    return stripped


def _setup_fake_alignment(monkeypatch, words_spec, banks=None):
    """Install lightweight fakes so _align_recording runs end-to-end without kalpy/native/models."""
    words = [{'word': word, 'lang': lang} for word, lang, _, _ in words_spec]

    labels = []
    # Leading inter-word silence
    labels.extend(
        SimpleNamespace(word=None, lang=words[0]['lang'], candidate=0, context=(0, 0), position=0)
        for _ in range(2)
    )
    for word_idx, (_, lang, phones, _) in enumerate(words_spec):
        if word_idx > 0:
            labels.extend(
                SimpleNamespace(word=None, lang=lang, candidate=0, context=(0, 0), position=0)
                for _ in range(3)
            )
        for pos, _ in enumerate(phones):
            labels.extend(
                SimpleNamespace(word=word_idx, lang=lang, candidate=0, context=(0, 0), position=pos)
                for _ in range(2)
            )
    # Trailing inter-word silence
    labels.extend(
        SimpleNamespace(word=None, lang=words[-1]['lang'], candidate=0, context=(0, 0), position=0)
        for _ in range(2)
    )

    frame_shift = 0.01
    duration = len(labels) * frame_shift

    class _FakeSegment:
        def __init__(self, path):
            self.path = path
            self.end = duration

    fake_kalpy_data = types.ModuleType('kalpy.data')
    fake_kalpy_data.Segment = _FakeSegment
    fake_kalpy = types.ModuleType('kalpy')
    fake_kalpy.data = fake_kalpy_data
    monkeypatch.setitem(sys.modules, 'kalpy', fake_kalpy)
    monkeypatch.setitem(sys.modules, 'kalpy.data', fake_kalpy_data)

    def _fake_resolve(rec_words, rec_banks, *args, **kwargs):
        variants = [
            [rec_banks[lang].candidate(phones)]
            for _, lang, phones, _ in words_spec
        ]
        sources = [source for _, _, _, source in words_spec]
        return variants, sources

    def _fake_joint_graph(rec_words, variants, silence_prons, rec_banks):
        hmms = {
            (rec_words[idx]['lang'], variant.ids, (0, 0)): None
            for idx, choices in enumerate(variants)
            for variant in choices
        }
        return SimpleNamespace(lines=['0 0'], pdf_columns=[], columns={}, labels=labels, hmms=hmms)

    def _fake_acoustics(seg, graph, rec_banks, *, retain_features=True):
        feats = {lang: [[0.0]] * len(labels) for lang in rec_banks} if retain_features else {}
        return _FakeRaw(len(labels)), frame_shift, feats

    def _fake_score_candidates(choices, hmms, cols, frames, *, candidate_weighting='uniform'):
        return codeswitch.normalize_candidate_scores(
            [
                {'phones': list(choice.phones), 'prior': choice.prior, 'forward_log_score': -1.0}
                for choice in choices
            ],
            len(frames),
            candidate_weighting=candidate_weighting,
        )

    def _fake_score_phone(bank, variant, index, context, alternatives, features, *, columns=None, raw_frames=None):
        names = list(dict.fromkeys([variant.phones[index], *(alternatives or ())]))
        return codeswitch.normalize_candidate_scores(
            [
                {'phones': [name], 'prior': 1.0, 'forward_log_score': -1.0}
                for name in names
            ],
            len(features),
            candidate_weighting='uniform',
        )

    monkeypatch.setattr(codeswitch, '_resolve_recording_variants', _fake_resolve)
    monkeypatch.setattr(codeswitch, 'JointGraph', _fake_joint_graph)
    monkeypatch.setattr(codeswitch, '_acoustics', _fake_acoustics)
    monkeypatch.setattr(
        codeswitch,
        '_native',
        SimpleNamespace(viterbi_align=lambda *args, **kwargs: (list(range(1, len(labels) + 1)), -17.5)),
    )
    monkeypatch.setattr(codeswitch, '_score_candidates', _fake_score_candidates)
    monkeypatch.setattr(codeswitch, '_score_phone', _fake_score_phone)
    return words, banks


def test_align_recording_default_vs_ipa_invariance_and_four_models(monkeypatch):
    words_spec = [
        ('about', 'en', ('AH0', 'B', 'AH1', 'AH2', 'ER0', 'ER1', 'ER2', 'CH'), 'dictionary'),
        ('noise', 'en', ('spn', 'spn', 'sil', '<eps>'), 'oov'),
        ('한글', 'ko', ('kʰ', 'ɐ', 'n', 'n', 'mː', 'tɕʰ'), 'dictionary'),
        ('bonjour', 'fr', ('b', 'ɔ̃', 'ʁ', 'mʲ'), 'dictionary'),
        ('mañana', 'es', ('d̪', 'a\u0303', 'ɲ', 'ɾ'), 'dictionary'),
    ]
    banks = {
        'en': _FakeBank(Path('/models/english_us_arpa.zip'), _stock_symbols('english_us_arpa')),
        'ko': _FakeBank(Path('/models/korean_mfa.zip'), _stock_symbols('korean_mfa')),
        'fr': _FakeBank(Path('/models/french_mfa.zip'), _stock_symbols('french_mfa')),
        'es': _FakeBank(Path('/models/spanish_mfa.zip'), _stock_symbols('spanish_mfa')),
    }
    words, banks = _setup_fake_alignment(monkeypatch, words_spec, banks)

    resolve_calls = []
    real_resolve = ipa_mod.resolve_phone_model
    monkeypatch.setattr(
        ipa_mod,
        'resolve_phone_model',
        lambda symbols: (resolve_calls.append(True), real_resolve(symbols))[1],
    )

    default_res = codeswitch._align_recording(
        'sample.wav', words, language_models=banks, entries={}, g2p_config=object(), score_candidates=True,
    )
    false_res = codeswitch._align_recording(
        'sample.wav', words, language_models=banks, entries={}, g2p_config=object(),
        score_candidates=True, include_ipa=False,
    )
    assert resolve_calls == []

    ipa_res = codeswitch._align_recording(
        'sample.wav', words, language_models=banks, entries={}, g2p_config=object(),
        score_candidates=True, include_ipa=True,
    )
    assert len(resolve_calls) == 4

    # Default and explicit include_ipa=False are byte-for-byte identical JSON without IPA keys.
    default_json = json.dumps(default_res, ensure_ascii=False, indent=2)
    false_json = json.dumps(false_res, ensure_ascii=False, indent=2)
    assert default_json == false_json
    for word in default_res['words']:
        assert 'phone_model' not in word
        assert all('ipa' not in phone for phone in word['phones'])

    # Stripping optional IPA fields recovers the exact default output (frame, interval, score, and silence invariance).
    assert json.dumps(_strip_ipa(ipa_res), ensure_ascii=False, indent=2) == default_json
    assert ipa_res['silence'] == default_res['silence']
    assert len(ipa_res['silence']) == 6  # leading + 4 inter-word + trailing

    # Verify phone_model stems and per-phone IPA labels while raw phones remain intact.
    en_word, noise_word, ko_word, fr_word, es_word = ipa_res['words']
    assert [w['phone_model'] for w in ipa_res['words']] == [
        'english_us_arpa', 'english_us_arpa', 'korean_mfa', 'french_mfa', 'spanish_mfa',
    ]

    en_phones = en_word['phones']
    assert [p['phone'] for p in en_phones] == ['AH0', 'B', 'AH1', 'AH2', 'ER0', 'ER1', 'ER2', 'CH']
    assert en_phones[0]['ipa'] == 'ə'
    assert en_phones[1]['ipa'] == 'b'
    assert en_phones[2]['ipa'] == 'ˈʌ'
    assert en_phones[3]['ipa'] == 'ˌʌ'
    assert en_phones[4]['ipa'] == 'ɚ'
    assert en_phones[5]['ipa'] == 'ˈɝ'
    assert en_phones[6]['ipa'] == 'ˌɝ'
    assert en_phones[7]['ipa'] == ipa_mod.phone_to_ipa('english_us_arpa', 'CH')
    assert isinstance(en_phones[7]['ipa'], str) and unicodedata.is_normalized('NFC', en_phones[7]['ipa'])

    # Silence and special symbols map to None without merging adjacent identical phones.
    assert [p['phone'] for p in noise_word['phones']] == ['spn', 'spn', 'sil', '<eps>']
    assert [p['ipa'] for p in noise_word['phones']] == [None, None, None, None]

    # Korean adjacent identical phones preserved; diacritics & length preserved in NFC.
    assert [p['phone'] for p in ko_word['phones']] == ['kʰ', 'ɐ', 'n', 'n', 'mː', 'tɕʰ']
    assert [p['ipa'] for p in ko_word['phones'][:5]] == ['kʰ', 'ɐ', 'n', 'n', 'mː']
    assert ko_word['phones'][5]['ipa'] == ipa_mod.phone_to_ipa('korean_mfa', 'tɕʰ')

    # French nasal & palatal diacritics preserved.
    assert [p['phone'] for p in fr_word['phones']] == ['b', 'ɔ̃', 'ʁ', 'mʲ']
    assert [p['ipa'] for p in fr_word['phones']] == [
        ipa_mod.phone_to_ipa('french_mfa', p) for p in ('b', 'ɔ̃', 'ʁ', 'mʲ')
    ]
    assert all(isinstance(p['ipa'], str) and unicodedata.is_normalized('NFC', p['ipa']) for p in fr_word['phones'])

    # Spanish preserves raw NFD phone string while IPA output is NFC normalized.
    assert [p['phone'] for p in es_word['phones']] == ['d̪', 'a\u0303', 'ɲ', 'ɾ']
    assert es_word['phones'][1]['ipa'] == unicodedata.normalize('NFC', 'a\u0303')
    assert all(isinstance(p['ipa'], str) and unicodedata.is_normalized('NFC', p['ipa']) for p in es_word['phones'])


def test_resolve_phone_model_exact_inventory_matching():
    for model_id in ('english_us_arpa', 'french_mfa', 'spanish_mfa', 'korean_mfa'):
        stock_map = _stock_symbols(model_id)
        assert ipa_mod.resolve_phone_model(stock_map) == model_id
        assert ipa_mod.resolve_phone_model(reversed(list(stock_map))) == model_id
        assert ipa_mod.resolve_phone_model(ipa_mod.MODEL_IPA_TABLES[model_id]) == model_id

    en_syms = _stock_symbols('english_us_arpa')
    assert ipa_mod.resolve_phone_model({k: v for k, v in en_syms.items() if k != 'ZH'}) is None
    assert ipa_mod.resolve_phone_model({**en_syms, 'AX0': 999}) is None
    assert ipa_mod.resolve_phone_model({**en_syms, 'nsn': 999}) is None
    assert ipa_mod.resolve_phone_model({**en_syms, 'SIL': 999}) is None
    assert ipa_mod.resolve_phone_model({**en_syms, 'AA0_B': 999}) is None
    assert ipa_mod.resolve_phone_model({'<eps>': 0, 'sil': 1, 'spn': 2, 'AH1': 3, 'K': 4}) is None
    assert ipa_mod.resolve_phone_model({'<eps>': 0, 'sil': 1, 'spn': 2}) is None
    assert ipa_mod.resolve_phone_model({}) is None
    assert ipa_mod.resolve_phone_model(None) is None
    assert ipa_mod.resolve_phone_model('english_us_arpa') is None
    assert ipa_mod.resolve_phone_model([*en_syms, 123]) is None


def test_language_model_resolve_phone_model_caches_positive_and_negative(monkeypatch):
    calls = []
    real_resolve = ipa_mod.resolve_phone_model

    def _counting_resolve(symbols):
        calls.append(symbols)
        return real_resolve(symbols)

    monkeypatch.setattr(ipa_mod, 'resolve_phone_model', _counting_resolve)

    stock_lm = object.__new__(codeswitch.LanguageModel)
    stock_lm.symbols = _stock_symbols('spanish_mfa')
    stock_lm._phone_model = codeswitch._UNRESOLVED_PHONE_MODEL

    custom_lm = object.__new__(codeswitch.LanguageModel)
    custom_lm.symbols = {'<eps>': 0, 'sil': 1, 'spn': 2, 'AH1': 3}
    custom_lm._phone_model = codeswitch._UNRESOLVED_PHONE_MODEL

    assert calls == []
    assert stock_lm.resolve_phone_model() == 'spanish_mfa'
    assert stock_lm.resolve_phone_model() == 'spanish_mfa'
    assert len(calls) == 1

    assert custom_lm.resolve_phone_model() is None
    assert custom_lm.resolve_phone_model() is None
    assert len(calls) == 2


def test_phone_model_resolves_renamed_stock_and_rejects_mismatched_stock_named(monkeypatch, tmp_path):
    _install_fake_praatio(monkeypatch)
    words_spec = [
        ('alpha', 'us_custom_tag', ('AH1', 'K'), 'dictionary'),
        ('mañana', 'castilian', ('d̪', 'a\u0303'), 'dictionary'),
        ('한글', 'kr', ('kʰ', 'ɐ'), 'dictionary'),
        ('bonjour', 'fr_custom', ('b', 'ɔ̃'), 'dictionary'),
        ('extra', 'en', ('AH1', 'K'), 'dictionary'),
        ('missing', 'en_short', ('AH1', 'K'), 'dictionary'),
        ('nosym', 'en_nosym', ('AH1', 'K'), 'dictionary'),
    ]
    en_syms = _stock_symbols('english_us_arpa')
    en_extra_syms = {**en_syms, 'AX0': len(en_syms)}
    en_missing_syms = {k: v for k, v in en_syms.items() if k != 'ZH'}
    banks = {
        'us_custom_tag': _FakeBank(Path('/custom/renamed_en_v99.zip'), en_syms),
        'castilian': _FakeBank(Path('/custom/renamed_es_archive.zip'), _stock_symbols('spanish_mfa')),
        'kr': _FakeBank(Path('/custom/renamed_ko_archive.zip'), _stock_symbols('korean_mfa')),
        'fr_custom': _FakeBank(Path('/custom/renamed_fr_archive.zip'), _stock_symbols('french_mfa')),
        'en': _FakeBank(Path('/models/english_us_arpa.zip'), en_extra_syms),
        'en_short': _FakeBank(Path('/models/english_us_arpa.zip'), en_missing_syms),
        'en_nosym': _FakeBank(Path('/models/english_us_arpa.zip')),
    }
    words, banks = _setup_fake_alignment(monkeypatch, words_spec, banks)

    result = codeswitch._align_recording(
        'sample.wav', words, language_models=banks, entries={}, g2p_config=object(),
        score_candidates=False, include_ipa=True,
    )
    en_renamed, es_renamed, ko_renamed, fr_renamed, en_extra, en_missing, en_nosym = result['words']

    assert en_renamed['lang'] == 'us_custom_tag'
    assert en_renamed['phone_model'] == 'english_us_arpa'
    assert [p['phone'] for p in en_renamed['phones']] == ['AH1', 'K']
    assert [p['ipa'] for p in en_renamed['phones']] == ['ˈʌ', 'k']

    assert es_renamed['phone_model'] == 'spanish_mfa'
    assert [p['phone'] for p in es_renamed['phones']] == ['d̪', 'a\u0303']
    assert [p['ipa'] for p in es_renamed['phones']] == ['d̪', unicodedata.normalize('NFC', 'a\u0303')]

    assert ko_renamed['phone_model'] == 'korean_mfa'
    assert [p['ipa'] for p in ko_renamed['phones']] == ['kʰ', 'ɐ']

    assert fr_renamed['phone_model'] == 'french_mfa'
    assert [p['ipa'] for p in fr_renamed['phones']] == ['b', 'ɔ̃']

    for unmatched in (en_extra, en_missing, en_nosym):
        assert unmatched['phone_model'] is None
        assert [p['phone'] for p in unmatched['phones']] == ['AH1', 'K']
        assert [p['ipa'] for p in unmatched['phones']] == [None, None]

    payload = json.loads(json.dumps(result, ensure_ascii=False))
    assert payload['words'][4]['phone_model'] is None
    assert [p['phone'] for p in payload['words'][4]['phones']] == ['AH1', 'K']
    assert [p['ipa'] for p in payload['words'][4]['phones']] == [None, None]

    tg_path = tmp_path / 'mixed_unmatched.TextGrid'
    multilingual_align.write_textgrid(result, tg_path)
    tg = json.loads(tg_path.read_text(encoding='utf8'))
    assert [t['name'] for t in tg['tiers']] == ['words', 'phones', 'language', 'phones_ipa']
    ipa_labels = [label for _, _, label in tg['tiers'][3]['entries']]
    assert ipa_labels[-6:] == ['⟨AH1⟩', '⟨K⟩', '⟨AH1⟩', '⟨K⟩', '⟨AH1⟩', '⟨K⟩']


def test_alignment_session_shared_alias_symlinks_order_invariant_and_lazy_cached(monkeypatch, tmp_path):
    stock_archive = tmp_path / 'english_us_arpa.zip'
    stock_archive.write_bytes(b'')
    stock_alias = tmp_path / 'aaa_custom_alias.zip'
    stock_alias.symlink_to(stock_archive)

    mismatch_dir = tmp_path / 'custom'
    mismatch_dir.mkdir()
    mismatch_archive = mismatch_dir / 'english_us_arpa.zip'
    mismatch_archive.write_bytes(b'')
    mismatch_alias = mismatch_dir / 'aaa_mismatch_alias.zip'
    mismatch_alias.symlink_to(mismatch_archive)

    stock_syms = _stock_symbols('english_us_arpa')
    mismatch_syms = {**stock_syms, 'AX0': len(stock_syms)}
    symbols_by_resolved = {
        stock_archive.resolve(): stock_syms,
        mismatch_archive.resolve(): mismatch_syms,
    }

    orderings = [
        (
            'a_alias',
            'z_en',
            {'a_alias': stock_alias, 'z_en': stock_archive},
            'a_bad_alias',
            'z_bad_en',
            {'a_bad_alias': mismatch_alias, 'z_bad_en': mismatch_archive},
            ['aaa_custom_alias.zip', 'aaa_mismatch_alias.zip'],
        ),
        (
            'z_alias',
            'a_en',
            {'a_en': stock_archive, 'z_alias': stock_alias},
            'z_bad_alias',
            'a_bad_en',
            {'a_bad_en': mismatch_archive, 'z_bad_alias': mismatch_alias},
            ['english_us_arpa.zip', 'english_us_arpa.zip'],
        ),
    ]

    real_language_model = codeswitch.LanguageModel
    real_resolve = ipa_mod.resolve_phone_model
    stock_outputs = []
    mismatch_outputs = []

    for alias_tag, canon_tag, stock_models, bad_alias_tag, bad_canon_tag, bad_models, expected_loaded in orderings:
        words_spec = [
            ('alpha', alias_tag, ('AH1', 'K'), 'explicit'),
            ('beta', canon_tag, ('AH1', 'K'), 'explicit'),
            ('gamma', bad_alias_tag, ('AH1', 'K'), 'explicit'),
            ('delta', bad_canon_tag, ('AH1', 'K'), 'explicit'),
        ]
        _setup_fake_alignment(monkeypatch, words_spec)
        session_words = [
            {'word': word, 'lang': lang, 'pronunciations': [' '.join(phones)]}
            for word, lang, phones, _ in words_spec
        ]

        loaded_paths = []

        class _FakeLanguageModel(real_language_model):
            def __init__(self, path, root):
                self.path = Path(path)
                self.silence = 'sil'
                self.symbols = symbols_by_resolved[self.path.resolve()]
                self._phone_model = codeswitch._UNRESOLVED_PHONE_MODEL
                loaded_paths.append(self.path)

            def candidate(self, phones, prior=1.0, silence=False):
                return SimpleNamespace(phones=tuple(phones), ids=tuple(phones), prior=prior, silence=silence)

        resolve_calls = []

        def _counting_resolve(symbols):
            resolve_calls.append(len(symbols) if symbols is not None else None)
            return real_resolve(symbols)

        monkeypatch.setattr(codeswitch, 'LanguageModel', _FakeLanguageModel)
        monkeypatch.setattr(ipa_mod, 'resolve_phone_model', _counting_resolve)

        all_models = {**stock_models, **bad_models}
        with codeswitch.alignment_session(session_words, all_models, generate_oovs=None) as align:
            assert [p.name for p in loaded_paths] == expected_loaded
            assert resolve_calls == []

            no_ipa = align('sample.wav', session_words, score_candidates=False)
            assert resolve_calls == []
            assert all('phone_model' not in w for w in no_ipa['words'])

            first_ipa = align('sample.wav', session_words, score_candidates=False, include_ipa=True)
            assert len(resolve_calls) == 2

            second_ipa = align('sample.wav', session_words, score_candidates=False, include_ipa=True)
            assert len(resolve_calls) == 2
            assert second_ipa == first_ipa

        w_alias, w_canon, w_bad_alias, w_bad_canon = first_ipa['words']
        assert w_alias['phone_model'] == 'english_us_arpa'
        assert w_canon['phone_model'] == 'english_us_arpa'
        assert [p['ipa'] for p in w_alias['phones']] == ['ˈʌ', 'k']
        assert [p['ipa'] for p in w_canon['phones']] == ['ˈʌ', 'k']

        assert w_bad_alias['phone_model'] is None
        assert w_bad_canon['phone_model'] is None
        assert [p['phone'] for p in w_bad_alias['phones']] == ['AH1', 'K']
        assert [p['phone'] for p in w_bad_canon['phones']] == ['AH1', 'K']
        assert [p['ipa'] for p in w_bad_alias['phones']] == [None, None]
        assert [p['ipa'] for p in w_bad_canon['phones']] == [None, None]

        stock_outputs.append((w_alias['phone_model'], [p['ipa'] for p in w_alias['phones']],
                              w_canon['phone_model'], [p['ipa'] for p in w_canon['phones']]))
        mismatch_outputs.append((w_bad_alias['phone_model'], [p['ipa'] for p in w_bad_alias['phones']],
                                 w_bad_canon['phone_model'], [p['ipa'] for p in w_bad_canon['phones']]))

    assert stock_outputs[0] == stock_outputs[1]
    assert mismatch_outputs[0] == mismatch_outputs[1]


def test_align_words_signature_and_include_ipa_forwarding(monkeypatch):
    for fn in (codeswitch.align_words, codeswitch._align_recording):
        param = inspect.signature(fn).parameters['include_ipa']
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is False

    # Existing alignment_session callbacks that do not declare include_ipa remain compatible by default.
    legacy_calls = []

    @contextmanager
    def _legacy_session(*args, **kwargs):
        def _align(audio, words, *, acoustic_scale=0.1, en_frame_bias=0.0, score_candidates=True):
            legacy_calls.append((audio, words, score_candidates))
            return {'duration': 0.1, 'frame_shift': 0.01, 'frames': 10, 'words': [], 'silence': []}
        yield _align

    monkeypatch.setattr(codeswitch, 'alignment_session', _legacy_session)
    codeswitch.align_words('a.wav', [{'word': 'hi', 'lang': 'en'}], {'en': Path('english_us_arpa.zip')})
    assert len(legacy_calls) == 1

    # Opting in forwards include_ipa=True.
    recorded = []

    @contextmanager
    def _ipa_session(*args, **kwargs):
        def _align(audio, words, *, acoustic_scale=0.1, en_frame_bias=0.0,
                   score_candidates=True, include_ipa=False):
            recorded.append(include_ipa)
            return {'duration': 0.1, 'frame_shift': 0.01, 'frames': 10, 'words': [], 'silence': []}
        yield _align

    monkeypatch.setattr(codeswitch, 'alignment_session', _ipa_session)
    codeswitch.align_words('a.wav', [{'word': 'hi', 'lang': 'en'}], {'en': Path('english_us_arpa.zip')}, include_ipa=False)
    codeswitch.align_words('a.wav', [{'word': 'hi', 'lang': 'en'}], {'en': Path('english_us_arpa.zip')}, include_ipa=True)
    assert recorded == [False, True]


def _sample_results():
    default_result = {
        'duration': 0.90,
        'frame_shift': 0.01,
        'frames': 90,
        'words': [
            {
                'word': 'about',
                'lang': 'en',
                'start_frame': 10,
                'end_frame': 30,
                'start': 0.10,
                'end': 0.30,
                'pronunciation_source': 'dictionary',
                'phones': [
                    {'phone': 'AH0', 'start_frame': 10, 'end_frame': 15, 'start': 0.10, 'end': 0.15},
                    {'phone': 'AH1', 'start_frame': 15, 'end_frame': 20, 'start': 0.15, 'end': 0.20},
                    {'phone': 'N', 'start_frame': 20, 'end_frame': 25, 'start': 0.20, 'end': 0.25},
                    {'phone': 'N', 'start_frame': 25, 'end_frame': 30, 'start': 0.25, 'end': 0.30},
                ],
            },
            {
                'word': 'oov',
                'lang': 'en',
                'start_frame': 40,
                'end_frame': 60,
                'start': 0.40,
                'end': 0.60,
                'pronunciation_source': 'oov',
                'phones': [
                    {'phone': 'spn', 'start_frame': 40, 'end_frame': 45, 'start': 0.40, 'end': 0.45},
                    {'phone': 'spn', 'start_frame': 45, 'end_frame': 50, 'start': 0.45, 'end': 0.50},
                    {'phone': 'sil', 'start_frame': 50, 'end_frame': 55, 'start': 0.50, 'end': 0.55},
                    {'phone': '<eps>', 'start_frame': 55, 'end_frame': 60, 'start': 0.55, 'end': 0.60},
                ],
            },
            {
                'word': 'mañana',
                'lang': 'es',
                'start_frame': 70,
                'end_frame': 80,
                'start': 0.70,
                'end': 0.80,
                'pronunciation_source': 'dictionary',
                'phones': [
                    {'phone': 'd̪', 'start_frame': 70, 'end_frame': 75, 'start': 0.70, 'end': 0.75},
                    {'phone': 'a\u0303', 'start_frame': 75, 'end_frame': 80, 'start': 0.75, 'end': 0.80},
                ],
            },
        ],
        'silence': [
            {'lang': 'en', 'start_frame': 0, 'end_frame': 10, 'start': 0.00, 'end': 0.10},
            {'lang': 'en', 'start_frame': 30, 'end_frame': 40, 'start': 0.30, 'end': 0.40},
            {'lang': 'es', 'start_frame': 60, 'end_frame': 70, 'start': 0.60, 'end': 0.70},
            {'lang': 'es', 'start_frame': 80, 'end_frame': 90, 'start': 0.80, 'end': 0.90},
        ],
    }
    ipa_result = json.loads(json.dumps(default_result))
    codeswitch._attach_ipa(ipa_result, {'en': 'english_us_arpa', 'es': 'spanish_mfa'})
    return default_result, ipa_result


def test_write_textgrid_default_byte_identical_and_phones_ipa_tier(monkeypatch, tmp_path):
    _install_fake_praatio(monkeypatch)
    default_result, ipa_result = _sample_results()

    default_path = tmp_path / 'default.TextGrid'
    suppressed_path = tmp_path / 'suppressed.TextGrid'
    ipa_path = tmp_path / 'ipa.TextGrid'

    # Existing two-argument writer API preserves ordinary three-tier TextGrid byte-for-byte.
    multilingual_align.write_textgrid(default_result, default_path)
    multilingual_align.write_textgrid(ipa_result, suppressed_path, include_ipa=False)
    assert default_path.read_bytes() == suppressed_path.read_bytes()

    default_grid = json.loads(default_path.read_text(encoding='utf8'))
    assert [t['name'] for t in default_grid['tiers']] == ['words', 'phones', 'language']

    # Writing TextGrid must not recompute IPA via phone_to_ipa.
    monkeypatch.setattr(
        ipa_mod,
        'phone_to_ipa',
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('unexpected phone_to_ipa call')),
    )
    multilingual_align.write_textgrid(ipa_result, ipa_path)

    ipa_grid = json.loads(ipa_path.read_text(encoding='utf8'))
    assert [t['name'] for t in ipa_grid['tiers']] == ['words', 'phones', 'language', 'phones_ipa']
    assert ipa_grid['tiers'][:3] == default_grid['tiers']

    phones_entries = ipa_grid['tiers'][1]['entries']
    ipa_entries = ipa_grid['tiers'][3]['entries']
    # Every phone interval is preserved 1-to-1 with identical boundaries (no merging or splitting).
    assert [(s, e) for s, e, _ in ipa_entries] == [(s, e) for s, e, _ in phones_entries]
    assert [label for _, _, label in ipa_entries] == [
        'ə', 'ˈʌ', 'n', 'n',
        '⟨spn⟩', '⟨spn⟩', '⟨sil⟩', '⟨<eps>⟩',
        'd̪', unicodedata.normalize('NFC', 'a\u0303'),
    ]


def test_write_textgrid_all_unrepresentable_unknown_model_still_emits_tier(monkeypatch, tmp_path):
    _install_fake_praatio(monkeypatch)
    default_result, _ = _sample_results()
    for mapping in (
        {'en': None, 'es': None},
        {'en': 'custom_unknown_en', 'es': 'custom_unknown_es'},
    ):
        unknown_result = json.loads(json.dumps(default_result))
        codeswitch._attach_ipa(unknown_result, mapping)

        assert all(w['phone_model'] is None for w in unknown_result['words'])
        assert all(p['ipa'] is None for w in unknown_result['words'] for p in w['phones'])

        out = tmp_path / 'unknown.TextGrid'
        multilingual_align.write_textgrid(unknown_result, out)
        grid = json.loads(out.read_text(encoding='utf8'))
        assert [t['name'] for t in grid['tiers']] == ['words', 'phones', 'language', 'phones_ipa']
        phones_entries = grid['tiers'][1]['entries']
        ipa_entries = grid['tiers'][3]['entries']
        assert [(s, e) for s, e, _ in ipa_entries] == [(s, e) for s, e, _ in phones_entries]
        assert [label for _, _, label in ipa_entries] == [f'⟨{label}⟩' for _, _, label in phones_entries]


def test_write_textgrid_real_praatio_roundtrip(tmp_path):
    praatio_tg = pytest.importorskip('praatio.textgrid')
    default_result, ipa_result = _sample_results()

    default_path = tmp_path / 'default.TextGrid'
    suppressed_path = tmp_path / 'suppressed.TextGrid'
    ipa_path = tmp_path / 'ipa.TextGrid'

    multilingual_align.write_textgrid(default_result, default_path)
    multilingual_align.write_textgrid(ipa_result, suppressed_path, include_ipa=False)
    assert default_path.read_bytes() == suppressed_path.read_bytes()

    multilingual_align.write_textgrid(ipa_result, ipa_path)
    grid = praatio_tg.openTextgrid(str(ipa_path), includeEmptyIntervals=True)
    assert list(grid.tierNames) == ['words', 'phones', 'language', 'phones_ipa']

    phones_tier = grid.getTier('phones')
    ipa_tier = grid.getTier('phones_ipa')
    # Includes inter-word blank silence intervals as well as every phone interval.
    assert [(e.start, e.end) for e in ipa_tier.entries] == [(e.start, e.end) for e in phones_tier.entries]
    assert [e.label for e in ipa_tier.entries if e.label] == [
        'ə', 'ˈʌ', 'n', 'n',
        '⟨spn⟩', '⟨spn⟩', '⟨sil⟩', '⟨<eps>⟩',
        'd̪', unicodedata.normalize('NFC', 'a\u0303'),
    ]


def test_multilingual_align_cli_ipa_single_and_batch(monkeypatch, tmp_path):
    _install_fake_praatio(monkeypatch)
    monkeypatch.setattr(mfa_runtime, 'use_cli_runtime', lambda *args, **kwargs: None)
    monkeypatch.setattr(
        multilingual_align,
        'resolve_resources',
        lambda vocab, models, dicts, g2p_config=None: (
            {'en': Path('/models/english_us_arpa.zip'), 'es': Path('/models/spanish_mfa.zip')},
            {'en': Path('/models/english_us_arpa.dict'), 'es': Path('/models/spanish_mfa.dict')},
        ),
    )

    seen_calls = []

    @contextmanager
    def _fake_session(*args, **kwargs):
        def _align(audio, words, *, score_candidates=True, include_ipa=False):
            seen_calls.append(include_ipa)
            default_res, ipa_res = _sample_results()
            return ipa_res if include_ipa else default_res
        yield _align

    monkeypatch.setattr(multilingual_align, 'alignment_session', _fake_session)

    audio = tmp_path / 'clip.wav'
    audio.write_bytes(b'')
    transcript = tmp_path / 'clip.json'
    transcript.write_text(json.dumps([{'word': 'about', 'lang': 'en'}]), encoding='utf8')

    json_default = tmp_path / 'default.json'
    json_ipa = tmp_path / 'ipa.json'
    tg_default = tmp_path / 'default.TextGrid'
    tg_ipa = tmp_path / 'ipa.TextGrid'

    multilingual_align.main([str(audio), str(transcript), str(json_default)])
    multilingual_align.main([str(audio), str(transcript), str(json_ipa), '--ipa'])
    multilingual_align.main([str(audio), str(transcript), str(tg_default)])
    multilingual_align.main([str(audio), str(transcript), str(tg_ipa), '--ipa'])

    assert seen_calls == [False, True, False, True]

    default_res, _ = _sample_results()
    assert json_default.read_text(encoding='utf8') == json.dumps(default_res, ensure_ascii=False, indent=2) + '\n'

    ipa_payload = json.loads(json_ipa.read_text(encoding='utf8'))
    assert ipa_payload['words'][0]['phone_model'] == 'english_us_arpa'
    assert ipa_payload['words'][0]['phones'][1]['ipa'] == 'ˈʌ'
    assert ipa_payload['words'][1]['phones'][0]['ipa'] is None

    tg_default_payload = json.loads(tg_default.read_text(encoding='utf8'))
    tg_ipa_payload = json.loads(tg_ipa.read_text(encoding='utf8'))
    assert [t['name'] for t in tg_default_payload['tiers']] == ['words', 'phones', 'language']
    assert [t['name'] for t in tg_ipa_payload['tiers']] == ['words', 'phones', 'language', 'phones_ipa']

    # Batch mode propagates --ipa across both JSON and TextGrid outputs.
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(
        '\n'.join([
            json.dumps({'audio': 'clip.wav', 'transcript': 'clip.json', 'output': 'batch.json'}),
            json.dumps({'audio': 'clip.wav', 'transcript': 'clip.json', 'output': 'batch.TextGrid'}),
        ]) + '\n',
        encoding='utf8',
    )
    multilingual_align.main(['--batch', str(manifest), '--ipa'])
    assert seen_calls[-2:] == [True, True]
    assert 'phone_model' in json.loads((tmp_path / 'batch.json').read_text(encoding='utf8'))['words'][0]
    assert [t['name'] for t in json.loads((tmp_path / 'batch.TextGrid').read_text(encoding='utf8'))['tiers']] == [
        'words', 'phones', 'language', 'phones_ipa',
    ]


def test_codeswitch_cli_ipa_flag(monkeypatch, tmp_path):
    monkeypatch.setattr(mfa_runtime, 'use_cli_runtime', lambda *args, **kwargs: None)
    seen_include_ipa = []

    def _fake_align_words(audio, words, models, dictionaries=None, **kwargs):
        include_ipa = kwargs.get('include_ipa', False)
        seen_include_ipa.append(('include_ipa' in kwargs, include_ipa))
        default_res, ipa_res = _sample_results()
        return ipa_res if include_ipa else default_res

    monkeypatch.setattr(codeswitch, 'align_words', _fake_align_words)

    audio = tmp_path / 'clip.wav'
    audio.write_bytes(b'')
    transcript = tmp_path / 'clip.json'
    transcript.write_text(json.dumps([{'word': 'about', 'lang': 'en'}]), encoding='utf8')
    out_default = tmp_path / 'out_default.json'
    out_ipa = tmp_path / 'out_ipa.json'

    common = [
        '--ko-model', '/models/korean_mfa.zip',
        '--en-model', '/models/english_us_arpa.zip',
    ]
    codeswitch.main([str(audio), str(transcript), str(out_default), *common])
    codeswitch.main([str(audio), str(transcript), str(out_ipa), *common, '--ipa'])

    assert seen_include_ipa == [(False, False), (True, True)]
    default_res, _ = _sample_results()
    assert out_default.read_text(encoding='utf8') == json.dumps(default_res, ensure_ascii=False, indent=2) + '\n'
    ipa_data = json.loads(out_ipa.read_text(encoding='utf8'))
    assert ipa_data['words'][0]['phone_model'] == 'english_us_arpa'
    assert ipa_data['words'][0]['phones'][0]['ipa'] == 'ə'
    assert ipa_data['words'][1]['phones'][0]['ipa'] is None
