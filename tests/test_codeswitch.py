import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import wave

from test_mfa_align import make_model
from kaldi_rust.mfa_model import pack_mini_mono


class ForwardTest(unittest.TestCase):
    def test_sums_both_allocations_of_three_frames(self):
        from kaldi_rust.codeswitch import forward_score
        # Two phones, each with one emitting state, a self-loop and a 0.5 exit.
        arcs = [(0, 0, 0, 0, math.log(.5)), (0, 1, 0, 0, math.log(.5)),
                (1, 1, 1, 1, math.log(.5)), (1, 2, 1, 1, math.log(.5))]
        self.assertAlmostEqual(forward_score(arcs, 2, [[0., 0.]] * 3), math.log(.25))
        self.assertEqual(forward_score(arcs, 2, [[0., 0.]]), -math.inf)


class JointTest(unittest.TestCase):
    def test_monophone_compiler_accepts_boundary_context(self):
        from kaldi_rust import _native
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_model(root)
            hmm = _native._PronunciationHmm((root / 'tree').read_bytes(), (root / 'final.mdl').read_bytes())
            self.assertEqual(hmm.compile([1], 2, 3), hmm.compile([1], 0, 0))

    def test_switch_routes_colliding_pdf_ids_and_keeps_monolingual_context(self):
        from kaldi_rust import _native
        from kaldi_rust.codeswitch import Candidate, JointGraph
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_model(root)
            hmm = _native._PronunciationHmm((root / 'tree').read_bytes(), (root / 'final.mdl').read_bytes())
            banks = {lang: SimpleNamespace(hmm=hmm) for lang in ('ko', 'en')}
            silence = Candidate(('SIL',), 1., (1,))
            aa = Candidate(('AA',), 1., (14,))
            bb = Candidate(('B',), 1., (18,))
            words = [{'lang': lang} for lang in ('ko', 'en', 'en', 'ko')]
            graph = JointGraph(words, [[aa], [aa], [bb], [aa]], dict.fromkeys(banks, silence), banks)
            frames = []
            for lang, choice in [('ko', aa), ('ko', aa), ('en', aa), ('en', bb), ('ko', aa)]:
                frame = [-100.] * len(graph.columns)
                _, arcs = hmm.compile(choice.ids, 0, 0)
                frame[graph.columns[lang, arcs[0][3]]] = 0.
                frames.append(frame)
            path, _ = _native.viterbi_align('\n'.join(graph.lines), graph.pdf_columns, frames, beam=math.inf)
            labels = [graph.labels[i - 1] for i in path]
            self.assertEqual([x.word for x in labels], [0, 0, 1, 2, 3])
            self.assertEqual(labels[2].context, (0, bb.ids[0]))
            self.assertEqual(labels[3].context, (aa.ids[0], 0))

    def test_language_local_ids_fixed_interval_and_phone_times(self):
        import importlib.util
        if not all(importlib.util.find_spec(p) for p in ('_kalpy', 'montreal_forced_aligner')):
            self.skipTest('requires MFA runtime')
        from kaldi_rust.codeswitch import align_words
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_model(root)
            models = {}
            for lang, text in [('ko', '가\tAA\n'), ('en', 'test\tB\ntest\tB AA\n')]:
                models[lang] = root / (lang + '.zip')
                pack_mini_mono(root, models[lang])
                (root / (lang + '.dict')).write_text(text, encoding='utf8')
            wav = root / 'recording.wav'
            with wave.open(str(wav), 'wb') as f:
                f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                f.writeframes(bytes(16000))
            tags = [dict(word=w, lang=l) for w, l in [('가','ko'), ('test','en'), ('가','ko')]]
            tags[1]['phone_alternatives'] = {'B': ['AA']}
            result = align_words(wav, tags, models)  # Matching .dict files sit beside each model.
            words = result['words']
            self.assertEqual([w['word'] for w in words], ['가', 'test', '가'])
            for word in words:
                self.assertEqual(word['start_frame'], word['phones'][0]['start_frame'])
                self.assertEqual(word['end_frame'], word['phones'][-1]['end_frame'])
                self.assertTrue(all(p['end_frame'] > p['start_frame'] for p in word['phones']))
                self.assertTrue(any(c['delta_from_best'] == 0 for c in word['candidates']))
            self.assertEqual(len(words[1]['candidates']), 2)
            comparisons = words[1]['phones'][0]['candidates']
            self.assertEqual([c['phones'] for c in comparisons], [['B'], ['AA']])
            self.assertTrue(all(math.isfinite(c['forward_log_score']) for c in comparisons))
            self.assertTrue(all(a['end_frame'] <= b['start_frame'] for a,b in zip(words, words[1:])))


class MultilingualAlignmentTest(unittest.TestCase):
    def test_span_input_handles_switches_inside_tokens_and_newlines(self):
        from kaldi_rust.multilingual_align import tagged_words

        words = tagged_words('[ko] 내일\n[en]team meeting[ko]을 [fr]bonjour!')
        self.assertEqual([(w['lang'], w['word']) for w in words],
                         [('ko', '내일'), ('en', 'team'), ('en', 'meeting'), ('ko', '을'), ('fr', 'bonjour')])
        self.assertEqual(tagged_words("l'école.", 'fr-CA'), [dict(word="l'école", lang='fr-CA')])
        for malformed in ('hello [en] world', '[en][fr]bonjour', '[en]hi [fr', '[en]hi [fr]'):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                tagged_words(malformed)

    def test_three_model_cli_exports_same_intervals_without_rescoring(self):
        import importlib.util
        import json
        from unittest.mock import patch
        if not all(importlib.util.find_spec(p) for p in ('_kalpy', 'montreal_forced_aligner')):
            self.skipTest('requires MFA runtime')
        from praatio import textgrid
        from kaldi_rust.multilingual_align import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_model(root)
            wav = root / 'mix.wav'
            with wave.open(str(wav), 'wb') as f:
                f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                f.writeframes(bytes(16000))
            archive = root / 'model.zip'
            pack_mini_mono(root, archive)
            transcript = root / 'mix.txt'
            transcript.write_text('[en]same [fr-CA]same [zh]字 [en]same')
            args = []
            for lang, text in [('en', 'same\tAA'), ('fr-CA', 'same\tB'), ('zh', '字\tAA')]:
                lexicon = root / (lang + '.dict')
                lexicon.write_text(text + '\n')
                args.extend(['--model', f'{lang}={archive}', '--dict', f'{lang}={lexicon}'])
            output = root / 'mix.json'
            with patch('kaldi_rust.codeswitch._score_candidates', side_effect=AssertionError('rescoring')):
                main([str(wav), str(transcript), str(output), *args])
            result = json.loads(output.read_text())
            self.assertEqual(set(result), {'duration', 'frame_shift', 'frames', 'words', 'silence'})
            words = result['words']
            self.assertEqual([w['lang'] for w in words], ['en', 'fr-CA', 'zh', 'en'])
            self.assertEqual([w['phones'][0]['phone'] for w in words], ['AA', 'B', 'AA', 'AA'])
            self.assertFalse(any('candidates' in w for w in words))
            # Export the same alignment, independent of randomized feature dither.
            from kaldi_rust.multilingual_align import write_textgrid
            grid = root / 'mix.TextGrid'
            write_textgrid(result, grid)
            loaded = textgrid.openTextgrid(str(grid), includeEmptyIntervals=False)
            self.assertEqual(loaded.tierNames, ('words', 'phones', 'language'))
            for entry, word in zip(loaded.getTier('words').entries, words, strict=True):
                self.assertEqual(entry.label, word['word'])
                self.assertAlmostEqual(entry.start, word['start'])
                self.assertAlmostEqual(entry.end, word['end'])

    def test_tagged_resource_lookup_and_overrides(self):
        import importlib.util
        from unittest.mock import patch
        if not importlib.util.find_spec('montreal_forced_aligner'):
            self.skipTest('requires MFA runtime')
        from montreal_forced_aligner.models import AcousticModel, DictionaryModel
        from kaldi_rust.multilingual_align import resolve_resources, tagged_words

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            acoustic, lexicons = root / 'acoustic', root / 'dictionary'
            acoustic.mkdir()
            lexicons.mkdir()
            for name in ('english_us_arpa', 'my_model', 'mandarin_mfa'):
                (acoustic / (name + '.zip')).touch()
            for name in ('english_us_arpa', 'mandarin_china_mfa'):
                (lexicons / (name + '.dict')).touch()
            words = tagged_words('[en] hi [zh] 你 [en] bye')
            words.append(dict(lang='my_model', word='x', pronunciations=['p']))
            with patch.object(AcousticModel, 'pretrained_directory', return_value=acoustic), \
                 patch.object(DictionaryModel, 'pretrained_directory', return_value=lexicons):
                models, dictionaries = resolve_resources(words, {}, {})
                self.assertEqual(models, {'en': acoustic / 'english_us_arpa.zip',
                                          'zh': acoustic / 'mandarin_mfa.zip',
                                          'my_model': acoustic / 'my_model.zip'})
                self.assertEqual(dictionaries, {'en': lexicons / 'english_us_arpa.dict',
                                                 'zh': lexicons / 'mandarin_china_mfa.dict'})

                local = root / 'custom.zip'
                local.touch()
                local.with_suffix('.dict').touch()
                models, dictionaries = resolve_resources(words, {'en': local}, {})
                self.assertEqual(models['en'], local)
                self.assertEqual(dictionaries['en'], local.with_suffix('.dict'))
                _, dictionaries = resolve_resources(words, {}, {'zh': local.with_suffix('.dict')})
                self.assertEqual(dictionaries['zh'], local.with_suffix('.dict'))

                with self.assertRaisesRegex(ValueError, 'mfa model download acoustic french_mfa'):
                    resolve_resources(tagged_words('[fr] bonjour'), {}, {})
                (lexicons / 'english_us_arpa.dict').unlink()
                with self.assertRaisesRegex(ValueError, 'mfa model download dictionary english_us_arpa'):
                    resolve_resources(words, {}, {})
                with self.assertRaisesRegex(ValueError, 'invalid language key'):
                    resolve_resources([dict(word='x', lang='../outside')], {}, {})

    def test_batch_loads_distinct_models_and_dicts_once(self):
        import importlib.util
        import json
        from unittest.mock import patch
        if not all(importlib.util.find_spec(p) for p in ('_kalpy', 'montreal_forced_aligner')):
            self.skipTest('requires MFA runtime')
        from kaldi_rust import codeswitch
        from kaldi_rust.multilingual_align import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_model(root)
            bindings = []
            for lang, text in [('en', 'same\tAA'), ('fr', 'same\tB')]:
                model = root / f'{lang}.zip'
                pack_mini_mono(root, model)
                (root / f'{lang}.dict').write_text(text)
                bindings.extend(['--model', f'{lang}={model}'])
            # The alternate key shares both the English model and its lexicon.
            bindings.extend(['--model', f'us={root / "en.zip"}'])
            with wave.open(str(root / 'clip.wav'), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                wav.writeframes(bytes(16000))
            (root / 'one.txt').write_text('[en]same [fr]same')
            items = [dict(audio='clip.wav', transcript='one.txt', output='one.json'),
                     dict(audio='clip.wav', text='[us]same', output='two.json')]
            manifest = root / 'batch.jsonl'
            manifest.write_text('\n'.join(map(json.dumps, items)))
            with patch.object(codeswitch, 'LanguageModel', wraps=codeswitch.LanguageModel) as load, \
                 patch.object(codeswitch, '_dictionary', wraps=codeswitch._dictionary) as lexicon, \
                 patch.object(codeswitch, '_acoustics', wraps=codeswitch._acoustics) as scores:
                main(['--batch', str(manifest), *bindings])
            self.assertEqual(load.call_count, 2)
            self.assertEqual(lexicon.call_count, 2)
            self.assertEqual([set(call.args[2]) for call in scores.call_args_list], [{'en', 'fr'}, {'us'}])
            for filename, phones in [('one.json', ['AA', 'B']), ('two.json', ['AA'])]:
                result = json.loads((root / filename).read_text())
                self.assertEqual([w['phones'][0]['phone'] for w in result['words']], phones)

    def test_batch_rejects_duplicate_outputs_before_processing(self):
        from kaldi_rust.multilingual_align import read_batch
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'manifest.jsonl'
            line = '{"audio":"a.wav","text":"[en] hello","output":"a.json"}\n'
            manifest.write_text(line + line)
            with self.assertRaisesRegex(ValueError, 'manifest.jsonl:2: duplicate output'):
                read_batch(manifest, None)

class G2PBatchTest(unittest.TestCase):
    def test_only_generate_unique_missing_words_per_tag(self):
        from unittest.mock import Mock, patch
        from kaldi_rust import codeswitch

        with tempfile.TemporaryDirectory() as directory:
            shared = Path(directory) / 'same.dict'
            shared.write_text('known\t0.6\tAA\n', encoding='utf8')
            words = [dict(lang='en', word=w) for w in ('known', 'Missing', 'missing')]
            words += [dict(lang='fr', word='missing'),
                      dict(lang='en', word='given', pronunciations=['T'])]
            generate = Mock(side_effect=lambda lang, words: {'missing': {('B' if lang == 'en' else 'D',): 1.0}})
            with patch.object(codeswitch, 'LanguageModel'), codeswitch.alignment_session(
                    words, {lang: shared.with_suffix('.zip') for lang in ('en', 'fr')},
                    {'en': shared, 'fr': shared}, generate_oovs=generate) as align:
                entries = align.keywords['entries']
                self.assertEqual(entries['en']['known'], {('AA',): 0.6})
                self.assertEqual(entries['en']['missing'], {('B',): 1.0})
                self.assertEqual(entries['fr']['missing'], {('D',): 1.0})
            self.assertEqual([call.args for call in generate.call_args_list],
                             [('en', ['missing']), ('fr', ['missing'])])
            self.assertEqual(shared.read_text(), 'known\t0.6\tAA\n')

    def test_missing_g2p_and_partial_grapheme_coverage(self):
        import importlib.util
        from unittest.mock import patch
        if not importlib.util.find_spec('montreal_forced_aligner'):
            self.skipTest('requires MFA runtime')
        from montreal_forced_aligner.models import G2PModel
        from kaldi_rust.multilingual_align import generate_oovs

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'korean_mfa.zip'
            models = {'ko': path}
            with patch.object(G2PModel, 'get_pretrained_path', return_value=None):
                with self.assertRaisesRegex(ValueError, r'\[ko\].*서사.*mfa model download g2p korean_mfa'):
                    generate_oovs('ko', ['서사'], models=models, overrides={})
            path.touch()
            with patch('montreal_forced_aligner.models.G2PModel') as archive, \
                 patch('montreal_forced_aligner.g2p.generator.PyniniGenerator') as generator:
                archive.return_value.meta = {'graphemes': {'서'}, 'unicode_decomposition': False}
                with self.assertRaisesRegex(ValueError, 'cannot cover.*서사'):
                    generate_oovs('ko', ['서사'], models=models, overrides={'ko': path})
                archive.get_pretrained_path.assert_not_called()
                generator.return_value.rewriter.assert_not_called()

    def test_absent_g2p_override_allows_known_and_manual_words(self):
        from functools import partial
        from unittest.mock import Mock, patch
        from kaldi_rust import codeswitch
        from kaldi_rust.multilingual_align import G2PConfig, generate_oovs, resolve_resources

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'en.zip'
            model.touch()
            lexicon = root / 'en.dict'
            lexicon.write_text('known\t0.6\tAA\n', encoding='utf8')
            missing_g2p = root / 'missing_g2p.zip'
            g2p_config = G2PConfig(mfa_models={'en': missing_g2p})

            manual_words = [dict(lang='en', word='given', pronunciations=['AA'])]
            resolved_models, resolved_dicts = resolve_resources(
                manual_words, {'en': model}, {}, g2p_config=g2p_config)
            self.assertEqual(resolved_models, {'en': model})
            self.assertEqual(resolved_dicts, {})

            known_and_manual = [dict(lang='en', word='known'), *manual_words]
            resolved_models, resolved_dicts = resolve_resources(
                known_and_manual, {'en': model}, {'en': lexicon}, g2p_config=g2p_config)
            self.assertEqual(resolved_models, {'en': model})
            self.assertEqual(resolved_dicts, {'en': lexicon})

            generate = Mock(wraps=partial(
                generate_oovs, models=resolved_models, overrides=dict(g2p_config.mfa_models)))
            with patch.object(codeswitch, 'LanguageModel'):
                with codeswitch.alignment_session(
                        manual_words, resolved_models, {}, generate_oovs=generate):
                    pass
                with codeswitch.alignment_session(
                        known_and_manual, resolved_models, resolved_dicts, generate_oovs=generate) as align:
                    self.assertEqual(align.keywords['entries']['en']['known'], {('AA',): 0.6})
            generate.assert_not_called()

    def test_absent_g2p_override_still_fails_on_actual_oov(self):
        import importlib.util
        from functools import partial
        from unittest.mock import patch
        if not importlib.util.find_spec('montreal_forced_aligner'):
            self.skipTest('requires MFA runtime')
        from kaldi_rust import codeswitch
        from kaldi_rust.multilingual_align import G2PConfig, generate_oovs, resolve_resources

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'en.zip'
            model.touch()
            lexicon = root / 'en.dict'
            lexicon.write_text('known\t0.6\tAA\n', encoding='utf8')
            missing_g2p = root / 'missing_g2p.zip'
            g2p_config = G2PConfig(mfa_models={'en': missing_g2p})

            oov_words = [dict(lang='en', word='known'), dict(lang='en', word='unseen')]
            resolved_models, resolved_dicts = resolve_resources(
                oov_words, {'en': model}, {'en': lexicon}, g2p_config=g2p_config)
            self.assertEqual(resolved_models, {'en': model})
            self.assertEqual(resolved_dicts, {'en': lexicon})

            with patch.object(codeswitch, 'LanguageModel'):
                with self.assertRaisesRegex(ValueError, r'missing_g2p\.zip'):
                    with codeswitch.alignment_session(
                            oov_words, resolved_models, resolved_dicts,
                            generate_oovs=partial(
                                generate_oovs, models=resolved_models,
                                overrides=dict(g2p_config.mfa_models))):
                        pass
