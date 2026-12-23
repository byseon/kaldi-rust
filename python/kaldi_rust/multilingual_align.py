"""Align a recording or JSONL batch with language-tagged MFA models."""
import argparse
import json
from functools import partial
import sys
from pathlib import Path
import re
import tempfile
from typing import NamedTuple

from .codeswitch import CANDIDATE_WEIGHTINGS, _validate, alignment_session
from .g2p import (
    DICTIONARY_IDS,
    G2PConfig,
    LANG,
    build_g2p_config,
    generate_mfa_oovs,
    parse_g2p_engines,
    parse_g2p_voices,
)
from .score_export import score_tiers, scored_result, write_table

TABLE_SUFFIXES = ('.csv', '.tsv')
OUTPUT_SUFFIXES = ('.textgrid', '.json', '.csv', '.tsv')


# Model keys can name a language, dialect, or a particular acoustic inventory.
TAG = re.compile(r'\[(' + LANG + r')\]')
EDGE_PUNCTUATION = '.,!?;:，。！？、；：“”"…'


# Stable defaults. An exact MFA model ID also works as a tag.
MODEL_IDS = {
    'ab': 'abkhaz_cv', 'ba': 'bashkir_cv', 'be': 'belarusian_cv',
    'bg': 'bulgarian_mfa', 'cs': 'czech_mfa', 'cv': 'chuvash_cv',
    'de': 'german_mfa', 'el': 'greek_cv', 'en': 'english_us_arpa',
    'es': 'spanish_mfa', 'eu': 'basque_cv', 'fr': 'french_mfa',
    'gn': 'guarani_cv', 'ha': 'hausa_mfa', 'hr': 'croatian_mfa',
    'hu': 'hungarian_cv', 'hy': 'armenian_cv', 'it': 'italian_cv',
    'ja': 'japanese_mfa', 'ka': 'georgian_cv', 'kk': 'kazakh_cv',
    'kmr': 'kurmanji_cv', 'ko': 'korean_mfa', 'ky': 'kyrgyz_cv',
    'nl': 'dutch_cv', 'pl': 'polish_mfa', 'pt': 'portuguese_mfa',
    'ro': 'romanian_cv', 'ru': 'russian_mfa', 'sv': 'swedish_mfa',
    'sw': 'swahili_mfa', 'ta': 'tamil_cv', 'th': 'thai_mfa',
    'tr': 'turkish_mfa', 'tt': 'tatar_cv', 'ug': 'uyghur_cv',
    'uk': 'ukrainian_mfa', 'uz': 'uzbek_cv', 'vi': 'vietnamese_mfa',
    'zh': 'mandarin_mfa',
}


def tagged_words(text, default_lang=None):
    """Expand inline language spans without guessing language from spelling."""
    parts = TAG.split(text)
    spans = [(default_lang, parts[0]), *zip(parts[1::2], parts[2::2])]
    words = []
    for i, (lang, span) in enumerate(spans):
        if '[' in span or ']' in span:
            raise ValueError('invalid [language] tag in transcript')
        tokens = [t.strip(EDGE_PUNCTUATION) for t in span.split()]
        tokens = [t for t in tokens if t]
        if not tokens and i:
            raise ValueError(f'empty language span [{lang}]')
        if tokens and not lang:
            raise ValueError('add a [language] tag before the first word or supply one --model for plain text')
        words.extend(dict(word=word, lang=lang) for word in tokens)
    if not words:
        raise ValueError('transcript contains no words')
    return words


def model_paths(bindings):
    paths = {}
    for binding in bindings:
        lang, separator, path = binding.partition('=')
        if not separator or not re.fullmatch(LANG, lang) or not path:
            raise ValueError(f'expected LANG=PATH, got {binding!r}')
        if lang in paths:
            raise ValueError(f'duplicate binding for {lang}')
        paths[lang] = Path(path)
    return paths


def resolve_resources(words, models, dictionaries, *, g2p_config=None):
    """Look up only the model and dictionary pairs used in this recording."""
    _validate(words)
    config = G2PConfig() if g2p_config is None else build_g2p_config(g2p_engine=g2p_config)
    languages = dict.fromkeys(w['lang'] for w in words)
    for lang in languages:
        if not re.fullmatch(LANG, lang):
            raise ValueError(f'invalid language key {lang!r}')
    config.validate_for_tags(languages.keys(), allowed_tags=models.keys())
    needs_dictionary = {
        w['lang'] for w in words
        if 'pronunciations' not in w and not config.is_external(w['lang'])
    }
    unused = dictionaries.keys() - languages.keys() - models.keys()
    if unused:
        raise ValueError('dictionary supplied for unknown tag: ' + ', '.join(sorted(unused)))
    resolved_models = {}
    resolved_dicts = {}
    for lang in languages:
        model_id = MODEL_IDS.get(lang, lang)
        model = models.get(lang)
        if model is None:
            from montreal_forced_aligner.models import AcousticModel
            model = AcousticModel.get_pretrained_path(model_id)
            if model is None:
                raise ValueError(f'[{lang}] acoustic model {model_id!r} is not installed. '
                                 f'Use --model {lang}=PATH or install it with mfa model download acoustic {model_id}')
        else:
            model = Path(model)
            if not model.exists():
                raise ValueError(f'[{lang}] acoustic model not found: {model}')
        resolved_models[lang] = model
        if lang not in needs_dictionary:
            continue
        dictionary = dictionaries.get(lang)
        if dictionary is None:
            dictionary = model.with_suffix('.dict')
            if not dictionary.is_file():
                from montreal_forced_aligner.models import DictionaryModel
                dictionary_id = DICTIONARY_IDS.get(model.stem, model.stem)
                dictionary = DictionaryModel.get_pretrained_path(dictionary_id)
                if dictionary is None:
                    raise ValueError(f'[{lang}] missing dictionary {dictionary_id!r}. '
                                     f'Use --dict {lang}=PATH or mfa model download dictionary {dictionary_id}')
        else:
            dictionary = Path(dictionary)
            if not dictionary.is_file():
                raise ValueError(f'[{lang}] dictionary not found: {dictionary}')
        resolved_dicts[lang] = dictionary
    return resolved_models, resolved_dicts


def generate_oovs(lang, words, *, models, overrides):
    """Predict one complete pronunciation for each missing word in this tag."""
    return generate_mfa_oovs(lang, words, models=models, overrides=overrides)


def _has_ipa_output(result):
    return any(
        'phone_model' in word or any('ipa' in phone for phone in word.get('phones', ()))
        for word in result['words']
    )


def _format_ipa_tier_label(phone):
    """Render one phone's IPA tier label preserving a 1-to-1 phone interval.

    Representable phones use their NFC ``ipa`` string. Unrepresentable phones
    (``ipa is None``, including silence ``sil``, special symbols such as
    ``spn``/``<eps>``, unknown phones, or phones from an unknown acoustic model)
    are rendered visibly as ``⟨raw⟩`` so no interval is dropped or merged.
    """
    ipa = phone.get('ipa')
    if ipa:
        import unicodedata
        return unicodedata.normalize('NFC', ipa)
    return f'⟨{phone["phone"]}⟩'


def _has_score_output(result):
    return (
        'viterbi_score' in result
        or any('candidates' in word for word in result.get('words', ()))
    )


def _validate_utterance_id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('utterance_id must be a nonempty string')
    return value


def write_textgrid(result, path, *, include_ipa=None):
    """Write a Praat TextGrid with words, phones, language, and optional IPA/score tiers.

    When ``include_ipa`` is ``None`` (the default), the ``phones_ipa`` tier is
    included only if ``result`` carries IPA annotations, preserving the default
    three-tier TextGrid byte-for-byte. When ``result`` carries scored outputs
    and a top-level ``utterance_id``, score tiers from ``score_tiers()`` are
    appended. Inter-word ``silence`` intervals remain blank gaps across all
    tiers.
    """
    from praatio import textgrid

    duration = result['duration']
    words = result['words']
    grid = textgrid.Textgrid(0, duration)
    tiers = {
        'words': [(w['start'], w['end'], w['word']) for w in words],
        'phones': [(p['start'], p['end'], p['phone']) for w in words for p in w['phones']],
        'language': [(w['start'], w['end'], w['lang']) for w in words],
    }
    emit_ipa = _has_ipa_output(result) if include_ipa is None else bool(include_ipa)
    if emit_ipa:
        tiers['phones_ipa'] = [
            (p['start'], p['end'], _format_ipa_tier_label(p))
            for w in words for p in w['phones']
        ]
    for name, entries in tiers.items():
        grid.addTier(textgrid.IntervalTier(name, entries, 0, duration))
    if _has_score_output(result) and result.get('utterance_id'):
        for name, entries in score_tiers(result):
            grid.addTier(textgrid.IntervalTier(name, list(entries), 0, duration))
    grid.save(str(path), format='long_textgrid', includeBlankSpaces=True)


class Job(NamedTuple):
    audio: Path
    words: list
    output: Path
    utterance_id: str | None = None


def read_transcript(path, default_lang):
    text = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() == '.json':
        words = json.loads(text)
        _validate(words)
        return words
    return tagged_words(text, default_lang)


def read_batch(manifest, default_lang):
    jobs = []
    outputs = set()
    inputs = {manifest.resolve()}
    with manifest.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or ('transcript' in row) == ('text' in row):
                    raise ValueError('expected audio, output and exactly one of text or transcript')
                source = 'text' if 'text' in row else 'transcript'
                if not all(isinstance(row.get(key), str) and row[key].strip() for key in ('audio', 'output', source)):
                    raise ValueError('audio, output and transcript or text must be nonempty strings')
                audio = manifest.parent / row['audio']
                output = manifest.parent / row['output']
                if output.suffix.lower() not in OUTPUT_SUFFIXES:
                    raise ValueError('output must end in .TextGrid, .json, .csv, or .tsv')
                utterance_id = row.get('utterance_id')
                if utterance_id is not None:
                    utterance_id = _validate_utterance_id(utterance_id)
                if output.resolve() in outputs:
                    raise ValueError(f'duplicate output {output}')
                inputs.add(audio.resolve())
                outputs.add(output.resolve())
                if source == 'text':
                    words = tagged_words(row['text'], default_lang)
                else:
                    transcript = manifest.parent / row['transcript']
                    inputs.add(transcript.resolve())
                    words = read_transcript(transcript, default_lang)
                jobs.append(Job(audio, words, output, utterance_id))
            except (OSError, ValueError) as exc:
                raise ValueError(f'{manifest}:{number}: {exc}') from exc
    if not jobs:
        raise ValueError(f'{manifest}: empty batch')
    conflicts = inputs & outputs
    if conflicts:
        raise ValueError(f'output also used as input: {min(conflicts)}')
    return jobs


def _job_requires_scoring(job, score_all):
    return score_all or job.output.suffix.lower() in TABLE_SUFFIXES


def _resolve_job_utterance_id(job):
    if job.utterance_id is not None:
        return _validate_utterance_id(job.utterance_id)
    if not job.audio.stem or not job.audio.stem.strip():
        raise ValueError(f'cannot infer utterance_id from {job.audio}; supply utterance_id explicitly')
    return job.audio.stem


def _validate_batch_utterance_ids(jobs, *, score_all=False):
    seen = {}
    for job in jobs:
        if not _job_requires_scoring(job, score_all):
            continue
        utterance_id = _resolve_job_utterance_id(job)
        audio_path = job.audio.resolve()
        previous = seen.get(utterance_id)
        if previous is not None and previous != audio_path:
            raise ValueError(
                f'ambiguous utterance_id {utterance_id!r} for distinct audio paths '
                f'({previous} and {audio_path}); supply explicit utterance_id per batch row'
            )
        seen[utterance_id] = audio_path


def _resolve_result_utterance_id(result, output, *, utterance_id=None):
    if utterance_id is not None:
        return _validate_utterance_id(utterance_id)
    existing = result.get('utterance_id')
    if existing is not None:
        return _validate_utterance_id(existing)
    if not output.stem or not output.stem.strip():
        raise ValueError(f'cannot infer utterance_id from {output}; pass utterance_id explicitly')
    return output.stem


def write_result(result, output, *, utterance_id=None):
    output = Path(output)
    suffix = output.suffix.lower()
    if suffix not in OUTPUT_SUFFIXES:
        raise ValueError('output must end in .TextGrid, .json, .csv, or .tsv')
    if utterance_id is not None:
        utterance_id = _validate_utterance_id(utterance_id)
    if _has_score_output(result):
        resolved_id = _resolve_result_utterance_id(result, output, utterance_id=utterance_id)
        payload = scored_result(result, resolved_id)
    else:
        if suffix in TABLE_SUFFIXES:
            raise ValueError(
                f'{output.suffix} export requires scored alignment output '
                '(enable --score-candidates or --candidate-weighting)'
            )
        payload = result
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        if suffix == '.textgrid':
            write_textgrid(payload, staged)
        elif suffix in TABLE_SUFFIXES:
            write_table(payload, staged, '\t' if suffix == '.tsv' else ',')
        else:
            staged.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                encoding='utf8',
            )
        staged.replace(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', nargs='?', type=Path)
    parser.add_argument('transcript', nargs='?', type=Path, help='tagged UTF-8 text or a per-word .json transcript')
    parser.add_argument('output', nargs='?', type=Path, help='output .TextGrid, .json, .csv, or .tsv')
    parser.add_argument('--batch', type=Path, metavar='MANIFEST.jsonl', help='align multiple recordings with shared models')
    parser.add_argument('--utterance-id', default=None, metavar='ID',
                        help='explicit utterance ID for scored single-recording output (defaults to audio stem)')
    parser.add_argument('--model', action='append', default=[], metavar='LANG=PATH',
                        help='override the installed acoustic model for this tag')
    parser.add_argument('--dict', dest='dictionaries', action='append', default=[], metavar='LANG=PATH',
                        help='override the dictionary for this tag')
    parser.add_argument('--g2p', action='append', default=[], metavar='LANG=PATH',
                        help='override the installed MFA G2P model for missing words in this tag')
    parser.add_argument('--g2p-engine', action='append', default=[], metavar='ENGINE|LANG=ENGINE[,...]',
                        help='G2P engine globally (NAME), per tag (LANG=NAME), or comma-separated list '
                             '(repeatable; e.g. fr=espeak-ng,es=epitran,ko=g2pk2): mfa, espeak-ng, g2pk2, epitran, g2p_en')
    parser.add_argument('--g2p-voice', action='append', default=[], metavar='LANG=VOICE',
                        help='override the external G2P voice or language/script code for this tag')
    parser.add_argument('--ipa', action='store_true',
                        help='include optional model-specific IPA labels (JSON fields and TextGrid phones_ipa tier)')
    parser.add_argument('--trim-cmvn', action='store_true',
                        help='exclude quiet edges from CMVN statistics while decoding the full recording')
    parser.add_argument('--detect-quiet-pauses', action='store_true',
                        help='prefer silence during sustained low-energy audio pauses')
    parser.add_argument('--score-candidates', action='store_true',
                        help='opt in to fixed-interval word and phone pronunciation scoring '
                             '(implied for .csv and .tsv outputs)')
    parser.add_argument('--candidate-weighting', choices=CANDIDATE_WEIGHTINGS, default=None,
                        help='weighting for word candidate relative probabilities (uniform or prior; '
                             'default uniform; implies --score-candidates; phones always use uniform weighting)')
    args = parser.parse_args(argv)
    paths = (args.audio, args.transcript, args.output)
    if (args.batch and any(paths)) or (not args.batch and not all(paths)):
        parser.error('supply AUDIO TRANSCRIPT OUTPUT or --batch MANIFEST.jsonl')
    try:
        explicit_scoring = args.score_candidates or args.candidate_weighting is not None
        if args.batch and args.utterance_id is not None:
            raise ValueError('--utterance-id cannot be used with --batch; set utterance_id per manifest row')
        utterance_id = _validate_utterance_id(args.utterance_id) if args.utterance_id is not None else None
        models = model_paths(args.model)
        dictionaries = model_paths(args.dictionaries)
        overrides = model_paths(args.g2p)
        default_engine, engine_overrides = parse_g2p_engines(args.g2p_engine)
        voice_overrides = parse_g2p_voices(args.g2p_voice)
        g2p_config = build_g2p_config(
            g2p_engine=default_engine,
            g2p_engines=engine_overrides,
            g2p_voices=voice_overrides,
            g2p_models=overrides,
        )
        default_lang = next(iter(models)) if len(models) == 1 else None
        if args.batch:
            jobs = read_batch(args.batch, default_lang)
            _validate_batch_utterance_ids(jobs, score_all=explicit_scoring)
        else:
            if args.output.suffix.lower() not in OUTPUT_SUFFIXES:
                raise ValueError('output must end in .TextGrid, .json, .csv, or .tsv')
            jobs = [Job(args.audio, read_transcript(args.transcript, default_lang), args.output, utterance_id)]
            if _job_requires_scoring(jobs[0], explicit_scoring):
                _resolve_job_utterance_id(jobs[0])
        from .mfa_runtime import use_cli_runtime
        use_cli_runtime('kaldi_rust.multilingual_align', sys.argv[1:] if argv is None else argv)
        vocabulary = [word for job in jobs for word in job.words]
        models, dictionaries = resolve_resources(vocabulary, models, dictionaries, g2p_config=g2p_config)
        if overrides.keys() - models.keys():
            raise ValueError('G2P supplied for unknown tag: ' + ', '.join(sorted(overrides.keys() - models.keys())))
        generate = partial(generate_oovs, models=models, overrides=overrides)
        base_align_kwargs = {}
        if args.ipa:
            base_align_kwargs['include_ipa'] = True
        if args.trim_cmvn:
            base_align_kwargs['trim_cmvn'] = True
        if args.detect_quiet_pauses:
            base_align_kwargs['detect_quiet_pauses'] = True
        with alignment_session(vocabulary, models, dictionaries, generate_oovs=generate,
                               g2p_engine=g2p_config.for_tags(models.keys())) as align:
            for job in jobs:
                job_scores = _job_requires_scoring(job, explicit_scoring)
                align_kwargs = dict(base_align_kwargs, score_candidates=job_scores)
                if job_scores:
                    align_kwargs['candidate_weighting'] = args.candidate_weighting or 'uniform'
                try:
                    result = align(job.audio, job.words, **align_kwargs)
                    if job_scores:
                        write_result(result, job.output, utterance_id=_resolve_job_utterance_id(job))
                    else:
                        write_result(result, job.output)
                except (OSError, ValueError, ImportError, RuntimeError) as exc:
                    raise ValueError(f'{job.audio}: {exc}') from exc
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
