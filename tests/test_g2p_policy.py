from contextlib import ExitStack, contextmanager, redirect_stderr
import importlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import wave

try:
    from test_mfa_align import make_model
except ModuleNotFoundError:
    from tests.test_mfa_align import make_model
from kaldi_rust.g2p import DEFAULT_ENGINE, parse_g2p_engines
from kaldi_rust.mfa_model import pack_mini_mono


_HAS_MFA = all(
    importlib.util.find_spec(pkg)
    for pkg in ('_kalpy', 'kalpy', 'montreal_forced_aligner', 'pynini')
)


class TestParseG2pEnginesCsv(unittest.TestCase):
    def test_csv_shorthand_and_whitespace(self):
        self.assertEqual(
            parse_g2p_engines(['fr=espeak-ng,es=epitran,ko=g2pk2']),
            (DEFAULT_ENGINE, {'fr': 'espeak-ng', 'es': 'epitran', 'ko': 'g2pk2'}),
        )
        self.assertEqual(
            parse_g2p_engines([' fr = espeak-ng , es = epitran , ko = g2pk2 ']),
            (DEFAULT_ENGINE, {'fr': 'espeak-ng', 'es': 'epitran', 'ko': 'g2pk2'}),
        )

    def test_global_default_mixed_with_overrides_and_repeated_flags(self):
        self.assertEqual(
            parse_g2p_engines(['espeak-ng,ko=g2pk2']),
            ('espeak-ng', {'ko': 'g2pk2'}),
        )
        self.assertEqual(
            parse_g2p_engines([' ko = g2pk2 , espeak-ng ']),
            ('espeak-ng', {'ko': 'g2pk2'}),
        )
        self.assertEqual(
            parse_g2p_engines(['espeak-ng', 'fr=epitran,ko=g2pk2']),
            ('espeak-ng', {'fr': 'epitran', 'ko': 'g2pk2'}),
        )
        self.assertEqual(
            parse_g2p_engines(['fr=espeak-ng,es=epitran', 'ko=g2pk2']),
            (DEFAULT_ENGINE, {'fr': 'espeak-ng', 'es': 'epitran', 'ko': 'g2pk2'}),
        )

    def test_rejects_empty_items(self):
        for bad in (
            [''],
            ['   '],
            [','],
            [',fr=espeak-ng'],
            ['fr=espeak-ng,'],
            ['fr=espeak-ng,,ko=g2pk2'],
            ['fr=espeak-ng, ,ko=g2pk2'],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_g2p_engines(bad)

    def test_rejects_duplicates_and_invalid_entries(self):
        for bad, pattern in (
            (['fr=espeak-ng,fr=epitran'], 'duplicate G2P engine binding for fr'),
            (['fr=espeak-ng, fr = epitran'], 'duplicate G2P engine binding for fr'),
            (['fr=espeak-ng,es=epitran', 'fr=mfa'], 'duplicate G2P engine binding for fr'),
            (['espeak-ng,epitran'], 'duplicate default G2P engine'),
            (['espeak-ng,ko=g2pk2', 'mfa'], 'duplicate default G2P engine'),
            (['espeak-ng', 'mfa,ko=g2pk2'], 'duplicate default G2P engine'),
            (['fr=espeak-ng,es=unknown'], 'unsupported G2P engine'),
            (['unknown,ko=g2pk2'], 'unsupported G2P engine'),
            (['fr=,ko=g2pk2'], 'expected ENGINE or LANG=ENGINE'),
            (['=espeak-ng,ko=g2pk2'], 'expected ENGINE or LANG=ENGINE'),
        ):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, pattern):
                    parse_g2p_engines(bad)


@contextmanager
def _patch_korean_g2p(predict_span):
    import kaldi_rust

    try:
        module = importlib.import_module('kaldi_rust.g2p_korean')
    except ImportError:
        stub = types.ModuleType('kaldi_rust.g2p_korean')
        stub.predict_span = predict_span
        with patch.dict(sys.modules, {'kaldi_rust.g2p_korean': stub}), \
             patch.object(kaldi_rust, 'g2p_korean', stub, create=True):
            yield predict_span
    else:
        with patch.object(module, 'predict_span', predict_span):
            yield predict_span


@contextmanager
def _cli_runtime(tree_bytes, mdl_bytes):
    """Use the real MFA runtime when installed, otherwise stub only missing runtime packages."""
    if _HAS_MFA:
        yield
        return

    from kaldi_rust import _native, codeswitch

    stubs = {}
    if not importlib.util.find_spec('montreal_forced_aligner'):
        mfa = types.ModuleType('montreal_forced_aligner')
        mfa_models = types.ModuleType('montreal_forced_aligner.models')
        mfa_g2p = types.ModuleType('montreal_forced_aligner.g2p')
        mfa_gen = types.ModuleType('montreal_forced_aligner.g2p.generator')
        mfa.models = mfa_models
        mfa.g2p = mfa_g2p
        mfa_g2p.generator = mfa_gen

        class _StubModel:
            @classmethod
            def get_pretrained_path(cls, model_id):
                return None

        def _clean_up_word(word, graphemes, unicode_decomposition=False):
            unknown = {ch for ch in word if ch not in graphemes}
            cleaned = ''.join(ch for ch in word if ch in graphemes)
            return cleaned, unknown

        mfa_models.AcousticModel = _StubModel
        mfa_models.DictionaryModel = _StubModel
        mfa_models.G2PModel = _StubModel
        mfa_gen.PyniniGenerator = object
        mfa_gen.clean_up_word = _clean_up_word
        stubs.update({
            'montreal_forced_aligner': mfa,
            'montreal_forced_aligner.models': mfa_models,
            'montreal_forced_aligner.g2p': mfa_g2p,
            'montreal_forced_aligner.g2p.generator': mfa_gen,
        })

    if not importlib.util.find_spec('pynini'):
        pynini = types.ModuleType('pynini')
        pynini_lib = types.ModuleType('pynini.lib')
        pynini_rewrite = types.ModuleType('pynini.lib.rewrite')
        pynini_rewrite.Error = type('Error', (Exception,), {})
        pynini.lib = pynini_lib
        pynini_lib.rewrite = pynini_rewrite
        stubs.update({
            'pynini': pynini,
            'pynini.lib': pynini_lib,
            'pynini.lib.rewrite': pynini_rewrite,
        })

    if not (importlib.util.find_spec('_kalpy') and importlib.util.find_spec('kalpy')):
        kalpy = types.ModuleType('kalpy')
        kalpy_data = types.ModuleType('kalpy.data')
        kalpy_utt = types.ModuleType('kalpy.utterance')
        kalpy.data = kalpy_data
        kalpy.utterance = kalpy_utt

        class _Segment:
            def __init__(self, path):
                self.path = path
                self.end = 1.0

        kalpy_data.Segment = _Segment
        kalpy_utt.Utterance = object
        stubs.update({
            'kalpy': kalpy,
            'kalpy.data': kalpy_data,
            'kalpy.utterance': kalpy_utt,
        })

    class _MiniLanguageModel:
        def __init__(self, path, root):
            self.silence = 'SIL'
            self.symbols = {'SIL': 1, 'AA': 14, 'B': 18}
            self.params = {'optional_silence_phone': 'SIL', 'position_dependent_phones': False}
            self.hmm = _native._PronunciationHmm(tree_bytes, mdl_bytes)

        def candidate(self, phones, prior, silence=False):
            try:
                ids = [self.symbols[p] for p in phones]
            except KeyError as exc:
                raise ValueError(f'phone {exc} missing from acoustic model in {phones}') from exc
            return codeswitch.Candidate(phones, prior, tuple(ids))

    class _ScoreRows(list):
        def copy(self):
            return _ScoreRows([row[:] for row in self])

        def tolist(self):
            return list(self)

    def _fake_acoustics(segment, graph, banks, *, retain_features=False):
        features = {lang: [[0.0]] * 100 for lang in banks} if retain_features else {}
        return _ScoreRows([[0.0] * len(graph.columns) for _ in range(100)]), 0.01, features

    with ExitStack() as stack:
        if stubs:
            stack.enter_context(patch.dict(sys.modules, stubs))
        try:
            importlib.import_module('kaldi_rust.mfa_runtime')
        except ImportError:
            import kaldi_rust

            runtime = types.ModuleType('kaldi_rust.mfa_runtime')
            runtime.use_cli_runtime = lambda *args, **kwargs: None
            stack.enter_context(patch.dict(sys.modules, {'kaldi_rust.mfa_runtime': runtime}))
            stack.enter_context(patch.object(kaldi_rust, 'mfa_runtime', runtime, create=True))
        else:
            stack.enter_context(patch('kaldi_rust.mfa_runtime.use_cli_runtime', lambda *args, **kwargs: None))
        stack.enter_context(patch.object(codeswitch, 'LanguageModel', _MiniLanguageModel))
        stack.enter_context(patch.object(codeswitch, '_acoustics', _fake_acoustics))
        yield


class ExternalG2PPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._assets = tempfile.TemporaryDirectory()
        root = Path(cls._assets.name)
        make_model(root)
        cls._tree_bytes = (root / 'tree').read_bytes()
        cls._mdl_bytes = (root / 'final.mdl').read_bytes()
        cls._model = root / 'mini.zip'
        pack_mini_mono(root, cls._model)
        cls._wav = root / 'clip.wav'
        with wave.open(str(cls._wav), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            stream.writeframes(bytes(32000))

    @classmethod
    def tearDownClass(cls):
        cls._assets.cleanup()

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(_cli_runtime(self._tree_bytes, self._mdl_bytes))

    def _run_cli(self, root, transcript, dicts, extra_args=(), *, predict_span=None, stderr=None):
        from kaldi_rust.multilingual_align import main

        if isinstance(transcript, str):
            transcript_path = root / 'transcript.txt'
            transcript_path.write_text(transcript, encoding='utf8')
        else:
            transcript_path = root / 'transcript.json'
            transcript_path.write_text(json.dumps(transcript, ensure_ascii=False), encoding='utf8')

        output = root / 'out.json'
        args = [str(self._wav), str(transcript_path), str(output)]
        for lang, text in dicts.items():
            lexicon = root / f'{lang}.dict'
            lexicon.write_text(text, encoding='utf8')
            args.extend(['--model', f'{lang}={self._model}', '--dict', f'{lang}={lexicon}'])
        args.extend(extra_args)

        stream = io.StringIO() if stderr is None else stderr
        with redirect_stderr(stream):
            if predict_span is None:
                main(args)
            else:
                with _patch_korean_g2p(predict_span):
                    main(args)
        return json.loads(output.read_text(encoding='utf8'))

    @staticmethod
    def _word_phones(result):
        return [
            (word['lang'], word['word'], [phone['phone'] for phone in word['phones']])
            for word in result['words']
        ]

    def test_english_variants_decode_each_recording_independently(self):
        from kaldi_rust import codeswitch

        class Scores(list):
            def tolist(self):
                return list(self)

        def acoustics(segment, graph, banks, *, retain_features):
            segment.end = 0.1
            row = [-100.0] * len(graph.columns)
            for label, column in zip(graph.labels, graph.pdf_columns):
                if label.phone == target:
                    row[column] = 0.0
            return Scores([row] * 10), 0.01, {}

        words = [dict(lang='en', word='read')]
        with patch('kaldi_rust.g2p_english._backend') as backend, \
                patch.object(codeswitch, '_acoustics', acoustics), \
                codeswitch.alignment_session(
                    words, {'en': self._model}, g2p_engines={'en': 'g2p_en_variants'}
                ) as align:
            predict = backend.return_value
            predict.return_value = ['AA']
            predict.homograph2features = {'read': (['AA'], ['B'], 'VBD')}
            for target in ('B', 'AA', 'B'):
                result = align(self._wav, words, score_candidates=False)
                self.assertEqual(self._word_phones(result), [('en', 'read', [target])])
                self.assertEqual(result['words'][0]['pronunciation_source'], 'g2p_en_variants')
            forced = [dict(lang='en', word='read', pronunciations=['AA'])]
            result = align(self._wav, forced, score_candidates=False)
            self.assertEqual(self._word_phones(result), [('en', 'read', ['AA'])])
            self.assertEqual(result['words'][0]['pronunciation_source'], 'explicit')
            predict.assert_called_once_with('read')

    def test_external_engine_phonemizes_contiguous_span_jointly_and_overrides_known_words(self):
        calls = []

        def fake_predict(lang, words, voice=None):
            calls.append((lang, list(words), voice))
            return [('B',), ('B', 'AA'), ('AA', 'B')]

        with tempfile.TemporaryDirectory() as directory:
            result = self._run_cli(
                Path(directory),
                '[ko] 학교 가요 같이',
                {'ko': '학교\tAA\n가요\tAA\n같이\tAA\n'},
                ['--g2p-engine', 'ko=g2pk2'],
                predict_span=fake_predict,
            )

        self.assertEqual(calls, [('ko', ['학교', '가요', '같이'], None)])
        self.assertEqual(
            self._word_phones(result),
            [
                ('ko', '학교', ['B']),
                ('ko', '가요', ['B', 'AA']),
                ('ko', '같이', ['AA', 'B']),
            ],
        )

    def test_unconfigured_tag_uses_dictionary_then_mfa_g2p_without_external_engine(self):
        calls = []
        mfa_words = []

        def fake_predict(lang, words, voice=None):
            calls.append((lang, list(words), voice))
            return [('B',), ('B', 'AA')]

        def fake_rewriter(word):
            mfa_words.append(word)
            return [types.SimpleNamespace(pronunciation='B')]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            en_g2p = root / 'en_g2p.zip'
            en_g2p.touch()
            with patch('montreal_forced_aligner.models.G2PModel') as g2p_model, \
                 patch('montreal_forced_aligner.g2p.generator.PyniniGenerator') as generator:
                g2p_model.return_value.meta = {
                    'graphemes': set('abcdefghijklmnopqrstuvwxyz'),
                    'unicode_decomposition': False,
                }
                generator.return_value.rewriter.side_effect = fake_rewriter
                result = self._run_cli(
                    root,
                    '[en] known oovword [ko] 학교 미등록어 [en] known',
                    {'ko': '학교\tAA\n', 'en': 'known\tAA\n'},
                    ['--g2p-engine', 'ko=g2pk2', '--g2p', f'en={en_g2p}'],
                    predict_span=fake_predict,
                )

        self.assertEqual(calls, [('ko', ['학교', '미등록어'], None)])
        self.assertEqual(mfa_words, ['oovword'])
        self.assertEqual(
            self._word_phones(result),
            [
                ('en', 'known', ['AA']),
                ('en', 'oovword', ['B']),
                ('ko', '학교', ['B']),
                ('ko', '미등록어', ['B', 'AA']),
                ('en', 'known', ['AA']),
            ],
        )

    def test_explicit_manual_token_splits_external_span_calls(self):
        calls = []
        responses = iter([
            [('AA',), ('B',)],
            [('B',), ('AA',)],
        ])

        def fake_predict(lang, words, voice=None):
            calls.append((lang, list(words), voice))
            return next(responses)

        transcript = [
            {'lang': 'ko', 'word': '가'},
            {'lang': 'ko', 'word': '나'},
            {'lang': 'ko', 'word': '다', 'pronunciations': ['B AA']},
            {'lang': 'ko', 'word': '가'},
            {'lang': 'ko', 'word': '라'},
        ]
        with tempfile.TemporaryDirectory() as directory:
            result = self._run_cli(
                Path(directory),
                transcript,
                {'ko': '가\tAA\n나\tAA\n다\tAA\n라\tAA\n'},
                ['--g2p-engine', 'ko=g2pk2'],
                predict_span=fake_predict,
            )

        self.assertEqual(
            calls,
            [
                ('ko', ['가', '나'], None),
                ('ko', ['가', '라'], None),
            ],
        )
        self.assertEqual(
            self._word_phones(result),
            [
                ('ko', '가', ['AA']),
                ('ko', '나', ['B']),
                ('ko', '다', ['B', 'AA']),
                ('ko', '가', ['B']),
                ('ko', '라', ['AA']),
            ],
        )

        manual_only_calls = []

        def unexpected_predict(lang, words, voice=None):
            manual_only_calls.append((lang, list(words), voice))
            return [('AA',) for _ in words]

        with tempfile.TemporaryDirectory() as directory:
            manual_result = self._run_cli(
                Path(directory),
                [{'lang': 'ko', 'word': '다', 'pronunciations': ['B']}],
                {'ko': '다\tAA\n'},
                ['--g2p-engine', 'ko=g2pk2'],
                predict_span=unexpected_predict,
            )

        self.assertEqual(manual_only_calls, [])
        self.assertEqual(self._word_phones(manual_result), [('ko', '다', ['B'])])

    def test_same_spelling_within_and_between_spans_gets_distinct_pronunciations(self):
        calls = []
        responses = iter([
            [('AA',), ('B',)],
            [('B', 'AA')],
        ])

        def fake_predict(lang, words, voice=None):
            calls.append((lang, list(words), voice))
            return next(responses)

        with tempfile.TemporaryDirectory() as directory:
            result = self._run_cli(
                Path(directory),
                '[ko] 배 배 [en] ok [ko] 배',
                {'ko': '배\tAA\n', 'en': 'ok\tAA\n'},
                ['--g2p-engine', 'ko=g2pk2'],
                predict_span=fake_predict,
            )

        self.assertEqual(
            calls,
            [
                ('ko', ['배', '배'], None),
                ('ko', ['배'], None),
            ],
        )
        self.assertEqual(
            self._word_phones(result),
            [
                ('ko', '배', ['AA']),
                ('ko', '배', ['B']),
                ('en', 'ok', ['AA']),
                ('ko', '배', ['B', 'AA']),
            ],
        )

    def test_g2p_voice_forwarded_to_external_engine(self):
        calls = []

        def fake_predict(lang, words, voice=None):
            calls.append((lang, list(words), voice))
            return [('B',), ('AA',)]

        with tempfile.TemporaryDirectory() as directory:
            result = self._run_cli(
                Path(directory),
                '[ko] 학교 가요',
                {'ko': '학교\tAA\n가요\tAA\n'},
                ['--g2p-engine', 'ko=g2pk2', '--g2p-voice', 'ko=standard'],
                predict_span=fake_predict,
            )

        self.assertEqual(calls, [('ko', ['학교', '가요'], 'standard')])
        self.assertEqual(
            self._word_phones(result),
            [
                ('ko', '학교', ['B']),
                ('ko', '가요', ['AA']),
            ],
        )

    def test_boundary_count_mismatch_fails(self):
        for returned in ([('AA',)], [('AA',), ('B',), ('AA',)], []):
            with self.subTest(returned_count=len(returned)), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                calls = []

                def fake_predict(lang, words, voice=None, out=returned):
                    calls.append((lang, list(words), voice))
                    return list(out)

                stderr = io.StringIO()
                with self.assertRaises(SystemExit) as exited:
                    self._run_cli(
                        root,
                        '[ko] 학교 가요',
                        {'ko': '학교\tAA\n가요\tAA\n'},
                        ['--g2p-engine', 'ko=g2pk2'],
                        predict_span=fake_predict,
                        stderr=stderr,
                    )

                self.assertNotEqual(exited.exception.code, 0)
                self.assertEqual(calls, [('ko', ['학교', '가요'], None)])
                self.assertTrue(stderr.getvalue().strip())
                self.assertFalse((root / 'out.json').exists())
