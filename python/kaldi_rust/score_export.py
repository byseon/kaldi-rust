"""Export fixed-interval M3.2 pronunciation scores with deterministic IDs."""
import csv
import json
from pathlib import Path

_INTERVAL_META = ('start', 'end', 'start_frame', 'end_frame', 'frame_count', 'candidate_weighting', 'comparison_status')
_DELTA_PER_FRAME_KEYS = ('forward_log_score_delta_per_frame', 'candidate_forward_gop', 'gop')
_CAND_BASE_SCALARS = ('prior', 'forward_log_score', 'delta_from_best', 'relative_probability')
_CAND_SCALARS = (*_CAND_BASE_SCALARS, 'gop', 'forward_log_score_delta_per_frame')
_WORD_KEYS = ('word', 'lang', 'aligned_candidate', 'phones', 'candidates', *_INTERVAL_META)
_PHONE_KEYS = ('phone', 'candidates', *_INTERVAL_META)
_CAND_REQUIRED_KEYS = ('phones', *_CAND_BASE_SCALARS)
TABLE_COLUMNS = (
    'utterance_id', 'word_id', 'phone_id', 'level', 'lang', 'word', 'phone',
    *_INTERVAL_META, 'candidate_index', 'is_aligned', 'candidate_phones', *_CAND_SCALARS,
)


def _delta_per_frame(candidate):
    for key in _DELTA_PER_FRAME_KEYS:
        if key in candidate:
            return candidate[key]
    raise ValueError('result does not contain pronunciation scores')


def _compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _cell(value):
    return '' if value is None else str(value)


def _require_id(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a non-empty string')
    return value


def _validate_scored(result, *, require_ids=False):
    if not isinstance(result, dict) or not isinstance(result.get('words'), list):
        raise ValueError('expected alignment result with a words list')
    def _check(item, keys):
        if not isinstance(item, dict) or not all(k in item for k in keys) or not isinstance(item['candidates'], list):
            raise ValueError('result does not contain pronunciation scores')
        for c in item['candidates']:
            if (not isinstance(c, dict) or not all(k in c for k in _CAND_REQUIRED_KEYS)
                    or not any(k in c for k in _DELTA_PER_FRAME_KEYS) or not isinstance(c['phones'], list)):
                raise ValueError('result does not contain pronunciation scores')
    for word in result['words']:
        _check(word, _WORD_KEYS)
        if not isinstance(word['phones'], list):
            raise ValueError('result does not contain pronunciation scores')
        for phone in word['phones']:
            _check(phone, _PHONE_KEYS)
    if require_ids:
        _require_id(result.get('utterance_id'), 'utterance_id')
        for word in result['words']:
            word_id = _require_id(word.get('word_id'), 'word_id')
            for phone in word['phones']:
                if phone.get('word_id') != word_id:
                    raise ValueError('scored phone is missing or mismatched word_id')
                _require_id(phone.get('phone_id'), 'phone_id')


def _intervals(words):
    for word in words:
        yield 'word', word, word, word['aligned_candidate']
    for word in words:
        for phone in word['phones']:
            yield 'phone', word, phone, 0


def scored_result(result, utterance_id=None):
    """Return a copy of a scored M3.2 result annotated with deterministic IDs."""
    _validate_scored(result)
    utt_id = _require_id(result.get('utterance_id') if utterance_id is None else utterance_id, 'utterance_id')
    words = [
        {**w, 'word_id': f'w{wi}', 'phones': [{**p, 'word_id': f'w{wi}', 'phone_id': f'w{wi}.p{pi}'} for pi, p in enumerate(w['phones'], 1)]}
        for wi, w in enumerate(result['words'], 1)
    ]
    return {**result, 'utterance_id': utt_id, 'words': words}


def write_table(result, path, delimiter=','):
    """Stream an annotated M3.2 scored result to CSV or TSV in long candidate format."""
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError(f'invalid delimiter: {delimiter!r}')
    _validate_scored(result, require_ids=True)
    utt_id = result['utterance_id']
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerow(TABLE_COLUMNS)
        for level, word, item, aligned in _intervals(result['words']):
            aligned_ok = isinstance(aligned, int) and not isinstance(aligned, bool)
            for idx, cand in enumerate(item['candidates']):
                delta_per_frame = _delta_per_frame(cand)
                gop_value = cand['gop'] if 'gop' in cand else delta_per_frame
                writer.writerow((
                    utt_id, word['word_id'], '' if level == 'word' else item['phone_id'],
                    level, _cell(word['lang']), _cell(word['word']), '' if level == 'word' else _cell(item['phone']),
                    *(_cell(item[k]) for k in _INTERVAL_META), str(idx),
                    'true' if aligned_ok and idx == aligned else 'false',
                    _compact_json(cand['phones']), *(_cell(cand[k]) for k in _CAND_BASE_SCALARS),
                    _cell(gop_value), _cell(delta_per_frame),
                ))


def score_tiers(result):
    """Return six Praat score tiers (JSON metadata plus legacy aligned numeric tiers)."""
    _validate_scored(result, require_ids=True)
    utt_id = result['utterance_id']
    tiers = {name: [] for name in ('word_scores', 'phone_scores', 'word_gop', 'word_relative_probability', 'phone_gop', 'phone_relative_probability')}
    for level, word, item, aligned in _intervals(result['words']):
        cands, start, end = item['candidates'], item['start'], item['end']
        tiers[f'{level}_scores'].append((start, end, _compact_json({
            'utterance_id': utt_id, 'word_id': word['word_id'], 'phone_id': None if level == 'word' else item['phone_id'],
            'frame_count': item['frame_count'], 'candidate_weighting': item['candidate_weighting'],
            'comparison_status': item['comparison_status'], 'aligned_candidate': aligned, 'candidates': cands,
        })))
        if isinstance(aligned, int) and not isinstance(aligned, bool) and 0 <= aligned < len(cands):
            aligned_cand = cands[aligned]
            for metric, val in (
                ('gop', _delta_per_frame(aligned_cand)),
                ('relative_probability', aligned_cand['relative_probability']),
            ):
                if val is not None:
                    tiers[f'{level}_{metric}'].append((start, end, str(val)))
    return list(tiers.items())
