import csv
from copy import deepcopy
import json
from unittest.mock import patch

import pytest

from kaldi_rust import multilingual_align as cli, score_export


def example():
    """The word and phone share boundaries but have different candidate sets."""
    best = dict(phones=['ɑ'], prior=1.0, forward_log_score=-4., delta_from_best=0.,
                relative_probability=1., gop=None)
    rival = dict(phones=['e'], prior=0.25, forward_log_score=-8., delta_from_best=-4.,
                 relative_probability=0.01, gop=-0.2)
    interval = dict(start=.1, end=.3, start_frame=10, end_frame=30, frame_count=20,
                    candidate_weighting='uniform', comparison_status='no_competitor')
    phone = dict(interval, phone='ɑ', ipa='ɑ', candidates=[best])
    word = dict(interval, word='한,"café"\tα', lang='ko', aligned_candidate=1,
                comparison_status='comparable', candidate_weighting='prior',
                candidates=[rival, dict(best, relative_probability=.99, gop=0.)],
                phones=[phone])
    return dict(duration=.5, words=[word], silence=[], viterbi_score=-4.)


def table(path, delimiter):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def test_scored_export_from_saved_json(tmp_path):
    result = example()
    original = deepcopy(result)
    cli.write_result(result, tmp_path / 'original.json', utterance_id='take-α')
    assert result == original
    saved = json.loads((tmp_path / 'original.json').read_text())
    word = saved['words'][0]
    assert word['word_id'] == 'w1'
    assert word['phones'][0]['phone_id'] == 'w1.p1'
    for ext in ('csv', 'tsv'):
        cli.write_result(saved, tmp_path / f'converted.{ext}')
    with (tmp_path / 'converted.csv').open(encoding='utf-8', newline='') as stream:
        header = tuple(next(csv.reader(stream)))
    assert header == score_export.TABLE_COLUMNS
    assert header[-2:] == ('gop', 'forward_log_score_delta_per_frame')
    rows = table(tmp_path / 'converted.csv', ',')
    assert rows == table(tmp_path / 'converted.tsv', '\t')
    assert {r['utterance_id'] for r in rows} == {'take-α'}
    assert [r['word'] for r in rows] == [word['word']] * 3
    by_key = {(r['word_id'], r['phone_id'], int(r['candidate_index'])): r for r in rows}
    for item, phone_id, aligned in [(word, '', 1), (word['phones'][0], 'w1.p1', 0)]:
        for i, candidate in enumerate(item['candidates']):
            row = by_key['w1', phone_id, i]
            assert float(row['start']) == item['start'] and float(row['end']) == item['end']
            assert json.loads(row['candidate_phones']) == candidate['phones']
            assert row['is_aligned'].lower() == str(i == aligned).lower()
            for field in ('prior', 'forward_log_score', 'delta_from_best', 'relative_probability', 'gop'):
                assert (float(row[field]) if row[field] else None) == candidate[field]
            assert row['forward_log_score_delta_per_frame'] == row['gop']


def test_praat_tiers_match_saved_candidates_and_selected_values(tmp_path):
    textgrid = pytest.importorskip('praatio.textgrid')
    result = example()
    out = tmp_path / 'scores.TextGrid'
    cli.write_result(result, out, utterance_id='take-α')
    grid = textgrid.openTextgrid(str(out), includeEmptyIntervals=False)
    word = result['words'][0]
    for level, item, phone_id, aligned in [('word', word, None, 1), ('phone', word['phones'][0], 'w1.p1', 0)]:
        entry, = grid.getTier(level + '_scores').entries
        assert (entry.start, entry.end) == (item['start'], item['end'])
        payload = json.loads(entry.label)
        assert (payload['utterance_id'], payload['word_id'], payload['phone_id']) == ('take-α', 'w1', phone_id)
        assert payload['candidates'] == item['candidates']
        assert payload['aligned_candidate'] == aligned
        for metric in ('gop', 'relative_probability'):
            value = item['candidates'][aligned][metric]
            actual = [(e.start, e.end, float(e.label)) for e in grid.getTier(f'{level}_{metric}').entries]
            assert actual == ([] if value is None else [(entry.start, entry.end, value)])


def test_batch_collision_precedes_all_writes(tmp_path):
    jobs = [dict(audio=folder + '/same.wav', text='[en] word', output=folder + '.csv')
            for folder in ('first', 'second')]
    manifest = tmp_path / 'batch.jsonl'
    manifest.write_text(''.join(json.dumps(job) + '\n' for job in jobs))
    with patch('kaldi_rust.mfa_runtime.use_cli_runtime'), \
         patch.object(cli, 'resolve_resources', side_effect=AssertionError('model loading')), \
         pytest.raises(SystemExit):
        cli.main(['--batch', str(manifest)])
    assert not list(tmp_path.glob('*.csv'))


def test_unscored_export_preserves_prior_file(tmp_path):
    result = dict(duration=.5, words=[], silence=[])
    path = tmp_path / 'existing.tsv'
    path.write_bytes(b'previous')
    with pytest.raises(ValueError):
        cli.write_result(result, path)
    assert path.read_bytes() == b'previous'
