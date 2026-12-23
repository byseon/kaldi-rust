"""Offline tests for optional English G2P."""
import unittest
from unittest.mock import Mock, patch

from kaldi_rust import g2p, g2p_english


class EnglishTests(unittest.TestCase):
    def test_engine_dispatch_and_stress(self):
        default, engines = g2p.parse_g2p_engines(['en=g2p_en'])
        config = g2p.build_g2p_config(default, engines)
        self.assertEqual(config.engine_for('fr'), 'mfa')
        self.assertTrue(config.is_external('en'))
        predict = Mock(return_value=['R', 'EH1', 'D', ' ', 'R', 'IY1', 'D'])
        with patch.object(g2p_english, '_backend', return_value=predict):
            phones = g2p.predict_span_phones(config.engine_for('en'), 'en', ['read', 'read'])
        predict.assert_called_once_with('read read')
        self.assertEqual(phones, [('R', 'EH1', 'D'), ('R', 'IY1', 'D')])

    def test_expansion_preserves_positions_and_context(self):
        predict = Mock(return_value=['AY1', ' ', 'HH', 'AE1', 'V', ' ', 'R', 'EH1', 'D',
                                     ' ', 'T', ' ', 'W', ' ', 'B', 'UH1', 'K', 'S', ' ', '.'])
        with patch.object(g2p_english, '_backend', return_value=predict), patch.object(
            g2p_english, '_group_count', side_effect=[1, 1, 1, 2, 2]
        ):
            words = ['I', 'have', 'read', '21', 'books.']
            phones = g2p_english.predict_span('en-US', words)
        predict.assert_called_once_with('I have read 21 books.')
        self.assertEqual(phones, [('AY1',), ('HH', 'AE1', 'V'), ('R', 'EH1', 'D'),
                                  ('T', 'W'), ('B', 'UH1', 'K', 'S')])

    def test_unexpected_split_fails_without_losing_context(self):
        predict = Mock(return_value=['K', ' ', 'D'])
        with patch.object(g2p_english, '_backend', return_value=predict):
            with self.assertRaisesRegex(ValueError, 'boundaries'):
                g2p_english.predict_span('en', ['cat'])
        predict.assert_called_once_with('cat')

    def test_invalid_output(self):
        for output in ([], ['!'], ['<unk>'], ['AH0', '<pad>']):
            with self.subTest(output=output), patch.object(
                g2p_english, '_backend', return_value=Mock(return_value=output)
            ), self.assertRaises(ValueError):
                g2p_english.predict_span('en', ['word'])

    def test_configuration_before_import(self):
        self.assertEqual(g2p_english.predict_span('en', []), [])
        with self.assertRaisesRegex(ValueError, 'English'):
            g2p_english.predict_span('ko', ['word'])
        with self.assertRaisesRegex(ValueError, 'voice'):
            g2p_english.predict_span('en', ['word'], voice='other')

    def test_missing_resources(self):
        with patch.object(g2p_english, '_backend', side_effect=LookupError):
            with self.assertRaisesRegex(RuntimeError, 'nltk.downloader'):
                g2p_english.predict_span('en', ['word'])
        with patch.object(g2p_english, '_backend', side_effect=ModuleNotFoundError(name='g2p_en')):
            with self.assertRaisesRegex(ImportError, 'g2p-english'):
                g2p.predict_span_phones('g2p_en', 'en', ['word'])

    def test_explicit_pronunciation_breaks_span(self):
        config = g2p.build_g2p_config({'en': 'g2p_en'})
        words = [{'lang': 'en', 'word': 'one'},
                 {'lang': 'en', 'word': 'two', 'pronunciations': ['T UW1']},
                 {'lang': 'en', 'word': 'three'}]
        self.assertEqual(list(g2p.contiguous_external_spans(words, config)),
                         [('en', 0, 1, ['one']), ('en', 2, 3, ['three'])])

    def test_variants_preserve_span_order_and_deduplicate(self):
        predict = Mock(return_value=['R', 'EH1', 'D', ' ', 'IH1', 'T', ' ', 'R', 'IY1', 'D'])
        past, present = ('R', 'EH1', 'D'), ('R', 'IY1', 'D')
        predict.homograph2features = {'read': (list(present), list(past), 'VBD')}
        with patch.object(g2p_english, '_backend', return_value=predict):
            choices = g2p.predict_span_variants('g2p_en_variants', 'en', ['Read', 'it', 'read'])
        predict.assert_called_once_with('Read it read')
        self.assertEqual(choices, [(past, present), (('IH1', 'T'),), (present, past)])

    def test_plain_g2p_en_keeps_one_prediction(self):
        predict = Mock(return_value=['R', 'EH1', 'D'])
        predict.homograph2features = {'read': (['R', 'IY1', 'D'], ['R', 'EH1', 'D'], 'VBD')}
        with patch.object(g2p_english, '_backend', return_value=predict):
            self.assertEqual(g2p.predict_span_variants('g2p_en', 'en', ['read']),
                             [(('R', 'EH1', 'D'),)])
