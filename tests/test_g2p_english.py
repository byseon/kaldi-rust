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

    def test_expansion_preserves_positions(self):
        predict = Mock(side_effect=[['T', ' ', 'W'], ['K', 'AE1', 'T', '!']])
        with patch.object(g2p_english, '_backend', return_value=predict):
            self.assertEqual(g2p_english.predict_span('en-US', ['21', 'cat!']),
                             [('T', 'W'), ('K', 'AE1', 'T')])

    def test_unexpected_split_regroups_by_word(self):
        predict = Mock(side_effect=[['K', ' ', 'D'], ['K', 'D']])
        with patch.object(g2p_english, '_backend', return_value=predict):
            self.assertEqual(g2p_english.predict_span('en', ["can't"]), [('K', 'D')])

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
