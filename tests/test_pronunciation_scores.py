import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from test_mfa_align import make_model
from kaldi_rust import codeswitch
from kaldi_rust.codeswitch import Candidate, _rank_candidates, align_words, normalize_candidate_scores
from kaldi_rust.mfa_model import pack_mini_mono


def _hmm(pdf, n_frames):
    return n_frames, [(s, s + 1, 0, pdf, 0.0) for s in range(n_frames)]


def _softmax(scores):
    peak = max(scores)
    exps = [math.exp(s - peak) for s in scores]
    return [e / sum(exps) for e in exps]


def _spans(result):
    return [(w['start'], w['end'], w['start_frame'], w['end_frame'],
             [(p['phone'], p['start'], p['end']) for p in w['phones']]) for w in result['words']]


class PronunciationScoringTest(unittest.TestCase):
    def _assert_close(self, actual, expected, places=9):
        for got, want in zip(actual, expected, strict=True):
            self.assertAlmostEqual(got, want, places=places)

    def _assert_delta_aliases(self, rows, expected=None):
        for idx, row in enumerate(rows):
            canonical = row['forward_log_score_delta_per_frame']
            self.assertEqual(row['candidate_forward_gop'], canonical)
            self.assertEqual(row['gop'], canonical)
            if expected is not None:
                want = expected[idx]
                if want is None:
                    self.assertIsNone(canonical)
                else:
                    self.assertAlmostEqual(canonical, want, places=9)

    def test_rank_candidates_board_cases(self):
        cands = [Candidate(('AA',), 0.25, (2,)), Candidate(('B',), 0.75, (3,))]
        frames = [[-6000.0, -6000.0], [-6000.0, -6000.0 - math.log(2.0)]]
        hmms = [_hmm(0, 2), _hmm(1, 2)]
        uniform = _rank_candidates(cands, hmms, {0: 0, 1: 1}, frames)
        prior = _rank_candidates(cands, hmms, {0: 0, 1: 1}, frames, candidate_weighting='prior')
        self.assertEqual([r['phones'] for r in uniform], [['AA'], ['B']])
        for rows, probs in [(uniform, (2.0 / 3.0, 1.0 / 3.0)), (prior, (0.4, 0.6))]:
            self._assert_close([r['forward_log_score'] for r in rows], (-12000.0, -12000.0 - math.log(2.0)))
            self._assert_close([r['delta_from_best'] for r in rows], (0.0, -math.log(2.0)))
            self._assert_close([r['relative_probability'] for r in rows], probs)
            self._assert_delta_aliases(rows, (0.0, -math.log(2.0) / 2.0))
        one = _rank_candidates(cands, [_hmm(0, 2), _hmm(1, 3)], {0: 0, 1: 1}, frames)
        self._assert_close(
            [one[0]['forward_log_score'], one[0]['delta_from_best'], one[0]['relative_probability'], one[1]['relative_probability']],
            [-12000.0, 0.0, 1.0, 0.0],
        )
        self.assertEqual([one[1]['forward_log_score'], one[1]['delta_from_best']], [None, None])
        self._assert_delta_aliases(one, (None, None))
        for row in _rank_candidates(cands, [_hmm(0, 3), _hmm(1, 4)], {0: 0, 1: 1}, frames):
            self.assertEqual(
                [row[k] for k in (
                    'forward_log_score', 'delta_from_best', 'relative_probability',
                    'forward_log_score_delta_per_frame', 'candidate_forward_gop', 'gop',
                )],
                [None] * 6,
            )

    def test_rank_candidates_zero_frames_and_underflow(self):
        cands = [Candidate(('AA',), 1.0, (2,)), Candidate(('B',), 1.0, (3,))]
        eps = [(1, [(0, 1, 0, -1, 0.0)]), (1, [(0, 1, 0, -1, -math.log(2.0))])]
        zero = _rank_candidates(cands, eps, {}, [])
        self._assert_close([r['relative_probability'] for r in zero], [2.0 / 3.0, 1.0 / 3.0])
        self._assert_delta_aliases(zero, (None, None))
        empty = _rank_candidates(cands[:1], [_hmm(0, 1)], {0: 0}, [])
        self.assertIsNone(empty[0]['relative_probability'])
        self._assert_delta_aliases(empty, (None,))
        wide = _rank_candidates(cands, [_hmm(0, 2), _hmm(1, 2)], {0: 0, 1: 1}, [[-5.0, -5000.0]] * 2)
        self._assert_close([r['relative_probability'] for r in wide], [1.0, 0.0])
        self._assert_delta_aliases(wide, (0.0, -4995.0))

    def test_normalize_candidate_scores_aliases_weighting_and_undefined(self):
        raw = [
            dict(phones=['AA'], prior=0.2, forward_log_score=-10.0),
            dict(phones=['B'], prior=0.8, forward_log_score=-10.0 - math.log(2.0)),
            dict(phones=['K'], prior=0.5, forward_log_score=-math.inf),
        ]
        uniform = normalize_candidate_scores(raw, frame_count=4, candidate_weighting='uniform')
        prior = normalize_candidate_scores(raw, frame_count=4, candidate_weighting='prior')
        self.assertEqual(uniform['comparison_status'], 'comparable')
        self.assertEqual(prior['comparison_status'], 'comparable')
        self._assert_close([c['relative_probability'] for c in uniform['candidates']], (2.0 / 3.0, 1.0 / 3.0, 0.0))
        self._assert_close([c['relative_probability'] for c in prior['candidates']], (1.0 / 3.0, 2.0 / 3.0, 0.0))
        expected_delta = (0.0, -math.log(2.0) / 4.0, None)
        self._assert_delta_aliases(uniform['candidates'], expected_delta)
        self._assert_delta_aliases(prior['candidates'], expected_delta)
        self.assertIsNone(uniform['candidates'][2]['forward_log_score'])
        self.assertIsNone(uniform['candidates'][2]['delta_from_best'])

        zero_frames = normalize_candidate_scores(raw[:2], frame_count=0, candidate_weighting='prior')
        self.assertEqual(zero_frames['comparison_status'], 'comparable')
        self._assert_close([c['relative_probability'] for c in zero_frames['candidates']], (1.0 / 3.0, 2.0 / 3.0))
        self._assert_delta_aliases(zero_frames['candidates'], (None, None))

        single = normalize_candidate_scores([raw[0], raw[2]], frame_count=4, candidate_weighting='prior')
        self.assertEqual(single['comparison_status'], 'no_competitor')
        self._assert_close([c['relative_probability'] for c in single['candidates']], (1.0, 0.0))
        self._assert_delta_aliases(single['candidates'], (None, None))

        none_finite = normalize_candidate_scores([raw[2]], frame_count=4, candidate_weighting='uniform')
        self.assertEqual(none_finite['comparison_status'], 'no_finite_candidates')
        self.assertIsNone(none_finite['candidates'][0]['relative_probability'])
        self._assert_delta_aliases(none_finite['candidates'], (None,))

    def test_align_words_scoring_integration(self):
        if not all(importlib.util.find_spec(p) for p in ('_kalpy', 'montreal_forced_aligner')):
            self.skipTest('requires MFA runtime')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_model(root)
            models = {}
            for lang, text in [('ko', '가\tAA\n'), ('en', 'test\t0.25\tB\ntest\t0.75\tAA\n')]:
                models[lang] = root / f'{lang}.zip'
                pack_mini_mono(root, models[lang])
                (root / f'{lang}.dict').write_text(text, encoding='utf8')
            wav = root / 'clip.wav'
            with wave.open(str(wav), 'wb') as f:
                f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                f.writeframes(bytes(16000))
            base = [{'word': '가', 'lang': 'ko'}, {'word': 'test', 'lang': 'en'}, {'word': '가', 'lang': 'ko'}]
            alts = [base[0], {**base[1], 'phone_alternatives': {'B': ['AA'], 'AA': ['B']}}, base[2]]
            extract_features = codeswitch._acoustics
            cached_features = None

            def replay(segment, graph, banks, *, retain_features):
                # Reuse a single dither realization when comparing weighting modes.
                nonlocal cached_features
                if cached_features is None:
                    cached_features = extract_features(segment, graph, banks, retain_features=True)
                else:
                    segment.load_audio()  # Kalpy sets the segment end when it loads the WAV.
                raw, shift, features = cached_features
                return raw, shift, features if retain_features else {}

            with patch.object(codeswitch, '_acoustics', side_effect=replay):
                with patch.object(codeswitch, '_score_candidates', side_effect=AssertionError('rescoring')):
                    unscored = align_words(wav, alts, models, score_candidates=False)
                uniform = align_words(wav, alts, models, score_candidates=True, candidate_weighting='uniform')
                prior = align_words(wav, alts, models, score_candidates=True, candidate_weighting='prior')
                no_alt = align_words(wav, base, models, score_candidates=True, candidate_weighting='uniform')
            self.assertFalse(any('candidates' in w or 'candidates' in w['phones'][0] for w in unscored['words']))
            for scored in (uniform, prior):
                json.dumps(scored, allow_nan=False)
                self.assertEqual((scored['silence'], _spans(scored)), (unscored['silence'], _spans(unscored)))
            kw, kp = uniform['words'][0], uniform['words'][0]['phones'][0]
            self.assertEqual((kw['comparison_status'], kp['comparison_status']), ('no_competitor', 'no_competitor'))
            self._assert_delta_aliases(kw['candidates'], (None,))
            self._assert_delta_aliases(kp['candidates'], (None,))
            self._assert_close([kw['candidates'][0]['relative_probability'], kp['candidates'][0]['relative_probability']], [1.0, 1.0])
            self.assertEqual((prior['words'][0]['candidate_weighting'], prior['words'][0]['phones'][0]['candidate_weighting']), ('prior', 'uniform'))
            uw, pw = uniform['words'][1], prior['words'][1]
            self.assertEqual((uw['candidate_weighting'], pw['candidate_weighting'], uw['comparison_status'], uw['frame_count']),
                             ('uniform', 'prior', 'comparable', uw['end_frame'] - uw['start_frame']))
            self.assertEqual(uw['candidates'][uw['aligned_candidate']]['phones'], [p['phone'] for p in uw['phones']])
            self.assertEqual([c['forward_log_score_delta_per_frame'] for c in uw['candidates']],
                             [c['forward_log_score_delta_per_frame'] for c in pw['candidates']])
            self._assert_delta_aliases(uw['candidates'])
            self._assert_delta_aliases(pw['candidates'])
            self._assert_close([c['relative_probability'] for c in uw['candidates']], _softmax([c['forward_log_score'] for c in uw['candidates']]))
            self._assert_close([c['relative_probability'] for c in pw['candidates']], _softmax([c['forward_log_score'] + math.log(c['prior']) for c in pw['candidates']]))
            up, p0 = uw['phones'][0], uw['phones'][0]['phone']
            self.assertEqual((up, up['candidate_weighting'], up['comparison_status']), (pw['phones'][0], 'uniform', 'comparable'))
            self.assertEqual([c['phones'] for c in up['candidates']], [[p0], ['AA' if p0 == 'B' else 'B']])
            p_raw = [c['forward_log_score'] for c in up['candidates']]
            self._assert_close([c['relative_probability'] for c in up['candidates']], _softmax(p_raw))
            self._assert_delta_aliases(up['candidates'], [(s - max(p_raw)) / up['frame_count'] for s in p_raw])
            sp = no_alt['words'][1]['phones'][0]
            self.assertEqual((sp['comparison_status'], [c['phones'] for c in sp['candidates']]), ('no_competitor', [[p0]]))
            self._assert_delta_aliases(sp['candidates'], (None,))
