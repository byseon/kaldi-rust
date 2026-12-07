"""Verify Kaldi archives and join both scorers to human phone-accuracy labels."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import pearsonr, spearmanr

from kaldi_rust.codeswitch import alignment_session
from kaldi_rust.feature_cli import _objects
from kaldi_rust.posterior_cli import iter_posteriors
from kaldi_rust.vector_tools_cli import _float_vector

# Match the 39-phone inventory and vowel-stress handling of the substitution probe.
VOWELS = 'AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split()
CONSONANTS = 'B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH'.split()


def transcript(words):
    tokens = []
    for word in words:
        phones = [p + '0' if p in VOWELS else p for p in word['phones']]
        alternatives = {}
        for phone in phones:
            stress = phone[-1] if phone[-1] in '012' else '0'
            alternatives[phone] = [p + stress if p in VOWELS else p for p in sorted(VOWELS + CONSONANTS)]
        tokens.append(dict(lang='en', word=word['text'], pronunciations=[' '.join(phones)],
                           phone_alternatives=alternatives))
    return tokens


def compare_vectors(folder):
    def vectors(name):
        return _objects('ark:' + str(folder / name), _float_vector)
    maximum = 0.
    count = 0
    for (key, left), (other_key, right) in zip(vectors('native.features'), vectors('rust.features'), strict=True):
        if key != other_key:
            raise ValueError(f'feature key mismatch at {key}, {other_key}')
        x, y = np.asarray(left.values()), np.asarray(right.values())
        np.testing.assert_allclose(x, y, atol=2e-5, rtol=2e-6, equal_nan=True, err_msg=key)
        finite = np.isfinite(x)
        if finite.any():
            maximum = max(maximum, float(np.max(abs(x[finite] - y[finite]))))
        count += 1
    return count, maximum


def phone_rows(folder, symbols):
    def post(name):
        return iter_posteriors('ark:' + str(folder / name))
    per_utterance = {}
    maximum = 0.
    for (key, left), (other_key, right) in zip(post('native.gop'), post('rust.gop'), strict=True):
        if key != other_key or key in per_utterance:
            raise ValueError(f'invalid utterance keys at {key}, {other_key}')
        rows = []
        for [(i, a)], [(j, b)] in zip(left, right, strict=True):
            if i != j or not np.isclose(a, b, atol=2e-5, rtol=2e-6):
                raise ValueError(f'GOP mismatch at {key}: {(i, a)} vs {(j, b)}')
            maximum = max(maximum, abs(a - b))
            if symbols[i] not in ('SIL', 'SPN', '<eps>'):
                rows.append((symbols[i], a))
        per_utterance[key] = rows
    return per_utterance, maximum


_FORWARD_SCORE_KEY = 'forward_log_score_delta_per_frame'
_LEGACY_FORWARD_SCORE_KEYS = ('candidate_forward_gop', 'gop')


def _forward_score(row):
    for key in (_FORWARD_SCORE_KEY, *_LEGACY_FORWARD_SCORE_KEYS):
        if key in row:
            return row[key]
    raise KeyError(_FORWARD_SCORE_KEY)


def evaluate(corpus, model, folder):
    labels = json.loads((corpus / 'resource/scores.json').read_text())
    waves = dict(line.split() for line in (folder / 'wav.scp').read_text().splitlines())
    pure = {int(i): p for p, i in (line.split() for line in (folder.parent / 'pure.txt').read_text().splitlines())}
    native, gop_error = phone_rows(folder, pure)
    count, feature_error = compare_vectors(folder)
    if native.keys() != waves.keys():
        raise ValueError('utterance coverage differs from the test shard')
    with alignment_session(transcript(labels[next(iter(waves))]['words']), {'en': model}) as align, \
            (folder / 'ratings.csv').open('w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['utterance_id', 'word_index', 'phone_index', 'phone', 'human_accuracy',
                         _FORWARD_SCORE_KEY, 'kaldi_gop'])
        for key, wav in waves.items():
            words = labels[key]['words']
            result = align(Path(wav), transcript(words), score_candidates=True)
            scores = iter(native[key])
            for wi, (word, ref) in enumerate(zip(result['words'], words, strict=True)):
                for pi, (interval, canonical, human) in enumerate(zip(
                        word['phones'], ref['phones'], ref['phones-accuracy'], strict=True)):
                    sym, score = next(scores)
                    if sym != re.sub(r'[012]$', '', canonical) or sym != re.sub(r'[012]$', '', interval['phone']):
                        raise ValueError(f'canonical phone mismatch at {key}/{wi}/{pi}')
                    writer.writerow([key, wi, pi, sym, human, interval['candidates'][0][_FORWARD_SCORE_KEY], score])
            if next(scores, None) is not None:
                raise ValueError(f'extra Kaldi phone at {key}')
    return dict(utterances=len(waves), feature_vectors=count, max_feature_difference=feature_error,
                max_gop_difference=gop_error)


def summarize(output, jobs, corpus):
    rows = []
    stats = []
    for i in range(jobs):
        folder = output / str(i)
        stats.append(json.loads((folder / 'parity.json').read_text()))
        with (folder / 'ratings.csv').open(encoding='utf-8', newline='') as f:
            rows.extend(csv.DictReader(f))
    gold = json.loads((corpus / 'resource/scores.json').read_text())
    keys = {l.split()[0] for l in (corpus / 'test/wav.scp').read_text().splitlines()}
    ids = [(r['utterance_id'], int(r['word_index']), int(r['phone_index'])) for r in rows]
    expected = {(k, wi, pi) for k in keys for wi,w in enumerate(gold[k]['words']) for pi in range(len(w['phones']))}
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError('missing or duplicated test-set phone rows')
    paired = [r for r in rows if _forward_score(r) and r['kaldi_gop']]
    y = [float(r['human_accuracy']) for r in paired]
    report = dict(utterances=len(keys), total_phones=len(rows), paired_phones=len(paired),
                  feature_vectors=sum(s['feature_vectors'] for s in stats),
                  max_feature_difference=max(s['max_feature_difference'] for s in stats),
                  max_gop_difference=max(s['max_gop_difference'] for s in stats))
    for method, x in (
        (_FORWARD_SCORE_KEY, [float(_forward_score(r)) for r in paired]),
        ('kaldi_gop', [float(r['kaldi_gop']) for r in paired]),
    ):
        report[method] = dict(pearson=float(pearsonr(y, x).statistic), spearman=float(spearmanr(y, x).statistic))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    score = sub.add_parser('score')
    for name in ('corpus', 'model', 'folder'):
        score.add_argument(name, type=Path)
    summary = sub.add_parser('summary')
    summary.add_argument('output', type=Path)
    summary.add_argument('jobs', type=int)
    summary.add_argument('corpus', type=Path)
    args = parser.parse_args()
    if args.command == 'score':
        print(json.dumps(evaluate(args.corpus, args.model, args.folder), indent=2))
    else:
        summarize(args.output, args.jobs, args.corpus)
