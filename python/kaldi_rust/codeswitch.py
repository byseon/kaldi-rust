"""Joint multilingual GMM-HMM alignment and optional fixed-interval pronunciation scoring.

When candidate scoring is enabled, each aligned word and aligned phone is scored
on its fixed Viterbi frame interval over its supplied competitor set (declared or
dictionary word pronunciations; the aligned phone plus any declared
``phone_alternatives``). Candidate ``relative_probability`` is a relative
distribution within that supplied candidate set, not a calibrated pronunciation
accuracy or human rating probability.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from itertools import groupby, product
import json
import math
from pathlib import Path
from typing import NamedTuple
import tempfile
from threading import Lock

from . import _native
from .g2p import (
    DICTIONARY_IDS,
    G2PConfig,
    build_g2p_config,
    contiguous_external_spans,
    generate_mfa_oovs,
    parse_g2p_engines,
    parse_g2p_voices,
    parse_tag_paths,
    predict_span_phones,
)


def _logadd(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def forward_score(arcs, final, frames):
    """Sum all HMM paths consuming exactly these frames. Epsilon arcs go forward."""
    epsilon = sorted((s, d, w) for s, d, _, pdf, w in arcs if pdf < 0)
    emitting = [(s, d, pdf, w) for s, d, _, pdf, w in arcs if pdf >= 0]

    def closure(values):
        for s, d, w in epsilon:
            values[d] = _logadd(values[d], values[s] + w)

    current = [-math.inf] * (final + 1)
    current[0] = 0.
    closure(current)
    for frame in frames:
        following = [-math.inf] * len(current)
        for s, d, pdf, w in emitting:
            following[d] = _logadd(following[d], current[s] + w + frame[pdf])
        closure(following)
        current = following
    return current[final]


@dataclass(frozen=True)
class Candidate:
    phones: tuple
    prior: float
    ids: tuple


def _dictionary(path, wanted):
    entries = defaultdict(dict)
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            fields = line.strip().split('\t')
            word = fields[0].lower()
            if not word or (wanted is not None and word not in wanted):
                continue
            if len(fields) not in (2, 3, 6):
                raise ValueError(f'{path}: expected an MFA tab-delimited entry for {word!r}')
            phones = tuple(fields[-1].split())
            prior = float(fields[1]) if len(fields) > 2 else 1.
            if not phones or not 0 < prior <= 1:
                raise ValueError(f'{path}: invalid pronunciation for {word!r}')
            entries[word][phones] = max(entries[word].get(phones, 0.), prior)
    return entries


def _validate(words):
    if not isinstance(words, list) or not words:
        raise ValueError('expected a nonempty JSON array of tagged words')
    for i, token in enumerate(words):
        if (not isinstance(token, dict) or not isinstance(token.get('lang'), str) or not token['lang'].strip()
                or not isinstance(token.get('word'), str) or not token['word'].strip()):
            raise ValueError(f'token {i}: expected nonempty word and lang strings')
        if 'pronunciations' in token:
            variants = token['pronunciations']
            if not isinstance(variants, list) or not variants or not all(
                    isinstance(p, str) and p.split() for p in variants):
                raise ValueError(f'token {i}: pronunciations must be a nonempty list of phone strings')
        contrasts = token.get('phone_alternatives', {})
        if not isinstance(contrasts, dict) or not all(
                isinstance(p, str) and len(p.split()) == 1 and isinstance(alts, list)
                and all(isinstance(q, str) and len(q.split()) == 1 for q in alts)
                for p, alts in contrasts.items()):
            raise ValueError(f'token {i}: expected a map from phones to lists of alternative phones')



_UNRESOLVED_PHONE_MODEL = object()


class HmmCache:
    """Share immutable native acoustic models across a fixed pool of sessions.

    The caller owns the cache. Drop it after opening all sessions to release
    its references. No archive, transcript or decoder scratch data is cached.
    """

    def __init__(self):
        self._lock = Lock()
        self._models = {}

    def _load(self, tree, model):
        key = (sha256(tree).digest(), sha256(model).digest())
        with self._lock:
            if key not in self._models:
                self._models[key] = _native._PronunciationHmm(tree, model)
            return self._models[key]


class LanguageModel:
    def __init__(self, path, root, *, hmm_cache=None):
        from montreal_forced_aligner.models import AcousticModel

        self.path = Path(path)
        self.archive = AcousticModel(self.path, root_directory=root)
        self.archive.validate_directory()
        self.params = self.archive.parameters
        self.silence = self.params['optional_silence_phone']
        table = (self.archive.directory / 'phones.txt').read_text(encoding='utf8')
        self.symbols = {name: int(idx) for name, idx in (line.split() for line in table.splitlines() if line)}
        self._phone_model = _UNRESOLVED_PHONE_MODEL
        load = _native._PronunciationHmm if hmm_cache is None else hmm_cache._load
        self.hmm = load(self.archive.tree_path.read_bytes(), self.archive.alignment_model_path.read_bytes())

    def resolve_phone_model(self):
        cached = getattr(self, '_phone_model', _UNRESOLVED_PHONE_MODEL)
        if cached is _UNRESOLVED_PHONE_MODEL:
            from . import ipa

            cached = ipa.resolve_phone_model(getattr(self, 'symbols', None))
            self._phone_model = cached
        return cached

    def candidate(self, phones, prior, silence=False):
        names = phones
        if self.params['position_dependent_phones'] and not silence:
            suffixes = ['S'] if len(phones) == 1 else ['B'] + ['I'] * (len(phones) - 2) + ['E']
            names = [f'{p}_{s}' for p, s in zip(phones, suffixes)]
        try:
            ids = [self.symbols[p] for p in names]
        except KeyError as exc:
            raise ValueError(f'phone {exc} missing from acoustic model in {phones}') from exc
        return Candidate(phones, prior, tuple(ids))


@dataclass
class Branch:
    word: int | None
    index: int
    lang: str
    candidate: Candidate


class TraceLabel(NamedTuple):
    word: int | None
    candidate: int
    position: int
    phone: str
    lang: str
    context: tuple


class JointGraph:
    """Expand lexical branches with their actual left and right phone contexts."""
    def __init__(self, words, variants, silence, banks):
        self.lines = []
        self.labels = []
        self.pdf_columns = []
        self.columns = {}
        self.states = 1  # global start state 0
        self.hmms = {}
        # Source and sink have empty context. A pause is optional at each
        # boundary and scored by the preceding language (first language at onset).
        branches = [None]
        preceding = [[]]
        frontier = [0]

        def layer(choices, optional=False):
            nonlocal frontier
            ids = list(range(len(branches), len(branches) + len(choices)))
            preceding.extend([frontier] * len(choices))
            branches.extend(choices)
            frontier = frontier + ids if optional else ids

        def pause(lang):
            layer([Branch(None, 0, lang, silence[lang])], optional=True)

        pause(words[0]['lang'])
        for i, (token, prons) in enumerate(zip(words, variants)):
            lang = token['lang']
            layer([Branch(i, k, lang, pron) for k, pron in enumerate(prons)])
            pause(lang)
        layer([None])
        sink = len(branches) - 1

        # A junction remembers both adjacent choices. This prevents combining
        # the HMM of one pronunciation with the context of a different one.
        junctions = {}
        following = defaultdict(list)
        for dst, sources in enumerate(preceding):
            for src in sources:
                junctions[src, dst] = self.states
                self.states += 1
                following[src].append(dst)
        for dst in following[0]:
            self.lines.append(f'0 {junctions[0, dst]} 0 0')
        for node, branch in enumerate(branches[1:-1], start=1):
            for prev, nxt in product(preceding[node], following[node]):
                left, right = branches[prev], branches[nxt]
                ctx = (left.candidate.ids[-1] if left and left.lang == branch.lang else 0,
                       right.candidate.ids[0] if right and right.lang == branch.lang else 0)
                key = (branch.lang, branch.candidate.ids, ctx)
                if key not in self.hmms:
                    self.hmms[key] = banks[branch.lang].hmm.compile(branch.candidate.ids, *ctx)
                self._connect(branch, ctx, junctions[prev, node], junctions[node, nxt], self.hmms[key])
        self.lines.extend(str(junctions[src, sink]) for src in preceding[sink])

    def _connect(self, branch, ctx, entry, exit_state, hmm):
        final, arcs = hmm
        base = self.states
        self.states += final + 1
        self.lines.append(f'{entry} {base} 0 0 {-math.log(branch.candidate.prior)}')
        for s, d, pos, pdf, logp in arcs:
            label = 0
            if pdf >= 0:
                column = self.columns.setdefault((branch.lang, pdf), len(self.columns))
                self.labels.append(TraceLabel(branch.word, branch.index, pos, branch.candidate.phones[pos],
                                              branch.lang, ctx))
                self.pdf_columns.append(column)
                label = len(self.labels)
            self.lines.append(f'{base+s} {base+d} {label} 0 {-logp}')
        self.lines.append(f'{base+final} {exit_state} 0 0')


def _positive_option(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'expected positive finite {label}, got {value!r}')
    return float(value)


def _snipped_bounds(canonical_count, hop, window):
    min_samples = canonical_count * hop - hop // 2
    max_samples = (canonical_count + 1) * hop - 1 - hop // 2
    lo = 0 if min_samples < window else 1 + (min_samples - window) // hop
    hi = 0 if max_samples < window else 1 + (max_samples - window) // hop
    return lo, hi


def _snipped_row_indices(canonical_count, native_count, hop, window):
    """Map unsnipped frame centers to nearest snipped row indices (ties -> lower)."""
    import numpy as np

    if canonical_count <= 0 or native_count <= 0 or hop <= 0 or window <= 0:
        raise ValueError('expected positive frame counts, hop, and window')
    centers = np.arange(canonical_count, dtype=np.int64) * (2 * hop) + hop
    lower = (centers - window) // (2 * hop)
    upper = lower + 1
    lower_dist = centers - (lower * (2 * hop) + window)
    upper_dist = (upper * (2 * hop) + window) - centers
    nearest = np.where(lower_dist <= upper_dist, lower, upper)
    return np.clip(nearest, 0, native_count - 1)


_KALPY_SAMPLE_FREQUENCY = 16000


def _cmvn_wave(wave):
    """Return a speech-bounded window for statistics only, or None for full CMVN."""
    import numpy as np

    active = np.flatnonzero(np.abs(wave) > 0.002)
    if not active.size:
        return None
    # Keep 20 ms of context on each side and require at least 100 ms for stats.
    pad = _KALPY_SAMPLE_FREQUENCY // 50
    start = max(0, int(active[0]) - pad)
    stop = min(len(wave), int(active[-1]) + 1 + pad)
    if stop - start < _KALPY_SAMPLE_FREQUENCY // 10 or stop - start == len(wave):
        return None
    return wave[start:stop]


def _acoustics(segment, graph, banks, *, retain_features, trim_cmvn=False, features_only=False):
    import numpy as np
    from kalpy.utterance import Utterance

    if not banks:
        raise ValueError('expected at least one acoustic model')

    shifts = set()
    origins = {}
    rates = {}
    for lang, bank in banks.items():
        opts = bank.archive.mfcc_options
        shifts.add(_positive_option(opts.get('frame_shift'), 'frame_shift'))
        raw_rate = opts.get('sample_frequency')
        if raw_rate is None:
            rates[lang] = None
        else:
            rate = _positive_option(raw_rate, 'sample_frequency')
            if rate != _KALPY_SAMPLE_FREQUENCY:
                raise ValueError(
                    f'model {lang!r} requests unsupported MFCC sample_frequency={raw_rate!r} Hz; '
                    f'only {_KALPY_SAMPLE_FREQUENCY} Hz acoustic models are supported '
                    f'(source WAV audio at any sample rate is resampled to {_KALPY_SAMPLE_FREQUENCY} Hz automatically)'
                )
            rates[lang] = rate
        snip = bool(opts['snip_edges'])
        raw_len = opts.get('frame_length') if snip else None
        origins[lang] = (snip, None if raw_len is None else _positive_option(raw_len, 'frame_length'))

    if len(shifts) != 1:
        raise ValueError('models must use the same frame shift and time origin')
    frame_shift = next(iter(shifts))
    homogeneous = len(set(origins.values())) == 1

    sample_freq = _KALPY_SAMPLE_FREQUENCY
    hop = int(sample_freq * 0.001 * frame_shift)
    if hop <= 0:
        raise ValueError(f'frame_shift {frame_shift}ms truncates to zero samples at {sample_freq}Hz')
    step_seconds = hop / sample_freq

    windows = {}
    if homogeneous:
        ordered = list(banks.items())
    else:
        if all(snip for snip, _ in origins.values()):
            raise ValueError('models must use the same frame shift and time origin')
        missing_rates = [lang for lang, rate in rates.items() if rate is None]
        if missing_rates:
            raise ValueError(
                f'mixed snip_edges models must explicitly specify sample_frequency={sample_freq} Hz '
                f'(missing for: {", ".join(missing_rates)})'
            )
        for lang, (snip, frame_length) in origins.items():
            if snip:
                window = int(sample_freq * 0.001 * _positive_option(frame_length, 'frame_length'))
                if window <= 0:
                    raise ValueError(f'frame_length {frame_length}ms truncates to zero samples at {sample_freq}Hz')
                windows[lang] = window
        ordered = sorted(banks.items(), key=lambda item: origins[item[0]][0])

    raw = None
    canonical_count = None
    snipped_counts = {}
    features_by_language = {}
    stats_wave = _cmvn_wave(segment.wave) if trim_cmvn else None
    for lang, bank in ordered:
        utterance = Utterance(segment, '')
        if stats_wave is None:
            feats = utterance.generate_features(bank.archive).numpy()
        else:
            from kalpy.feat.cmvn import CmvnComputer

            # Match Segment.kaldi_wave scaling. Decode every original frame.
            mfccs = bank.archive.mfcc_computer.compute_mfccs_for_export(
                np.round(stats_wave * 32768), compress=False,
            )
            stats = CmvnComputer().compute_cmvn_from_features([mfccs])
            feats = utterance.generate_features(bank.archive, cmvn=stats).numpy()
        native_count = len(feats)
        if native_count <= 0:
            raise ValueError('models must produce nonempty features on the same frame grid')
        if features_only:
            return None, step_seconds, {lang: feats}
        if homogeneous or lang not in windows:
            if canonical_count is None:
                canonical_count = native_count
                raw = np.empty((canonical_count, len(graph.columns)), dtype=np.float64)
            elif native_count != canonical_count:
                raise ValueError('models must produce nonempty features on the same frame grid')
        else:
            window = windows[lang]
            if snipped_counts.setdefault(window, native_count) != native_count:
                raise ValueError('models must produce nonempty features on the same frame grid')
            lo, hi = _snipped_bounds(canonical_count, hop, window)
            if not lo <= native_count <= hi:
                raise ValueError(
                    f'model {lang!r} produced {native_count} snipped frames; expected {lo}..{hi} '
                    f'for {canonical_count} unsnipped frames (hop={hop}, window={window} samples)'
                )
            feats = feats[_snipped_row_indices(canonical_count, native_count, hop, window)]
        if retain_features:
            features_by_language[lang] = feats
        pdfs = [pdf for l, pdf in graph.columns if l == lang]
        columns = [graph.columns[lang, pdf] for pdf in pdfs]
        raw[:, columns] = bank.hmm.scores(feats.tolist(), pdfs)
        del feats

    return raw, step_seconds, features_by_language


CANDIDATE_WEIGHTINGS = ('uniform', 'prior')


def _validate_candidate_weighting(candidate_weighting):
    if not isinstance(candidate_weighting, str) or candidate_weighting not in CANDIDATE_WEIGHTINGS:
        expected = ', '.join(repr(w) for w in CANDIDATE_WEIGHTINGS)
        raise ValueError(f'candidate_weighting must be one of {expected}; got {candidate_weighting!r}')
    return candidate_weighting


def _finite_forward_score(value):
    if value is None:
        return None
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        score = float(value)
        if score == -math.inf:
            return None
        if math.isfinite(score):
            return score
    raise ValueError(f'expected finite float, -inf, or None forward_log_score; got {value!r}')


def normalize_candidate_scores(candidates, frame_count, *, candidate_weighting='uniform'):
    """Normalize candidate forward log-scores over a fixed frame interval.

    Uses ``s_i = forward_log_score_i + ln(weight_i)`` over the supplied candidate
    set, with ``weight_i = 1`` for ``'uniform'`` and ``weight_i = prior_i`` for
    ``'prior'``, normalized by a max-shifted log-sum-exp softmax without precision
    loss on the log posterior.

    ``relative_probability`` is a relative distribution strictly within the
    supplied competitor set and is NOT a calibrated pronunciation accuracy or
    human rating probability.

    ``forward_log_score_delta_per_frame`` (also exposed under the compatibility
    aliases ``candidate_forward_gop`` and ``gop``) is the natural-log-per-frame
    gap over the supplied candidates,
    ``(forward_log_score_i - best_forward) / frame_count``, where
    ``best_forward`` is the maximum finite unweighted forward log-score on the
    same interval (including self). It is distinct from Kaldi's official
    ``compute-gop`` metric, is independent of priors, and is ``None`` when
    ``frame_count <= 0``, the candidate is impossible, or fewer than two finite
    candidates exist (``comparison_status != 'comparable'``).
    """
    weighting = _validate_candidate_weighting(candidate_weighting)
    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise ValueError(f'expected integer frame_count; got {frame_count!r}')

    items = list(candidates)
    raw_scores = [_finite_forward_score(c.get('forward_log_score')) for c in items]
    if weighting == 'prior':
        log_weights = [math.log(_positive_option(c.get('prior'), 'candidate prior weight')) for c in items]
    else:
        log_weights = [0.0] * len(items)

    finite_indices = [i for i, score in enumerate(raw_scores) if score is not None]
    if not finite_indices:
        normalized = [
            {
                **c,
                'forward_log_score': None,
                'delta_from_best': None,
                'relative_probability': None,
                'forward_log_score_delta_per_frame': None,
                'candidate_forward_gop': None,
                'gop': None,
            }
            for c in items
        ]
        return dict(
            frame_count=frame_count,
            candidate_weighting=weighting,
            comparison_status='no_finite_candidates',
            candidates=normalized,
        )

    best_forward = max(raw_scores[i] for i in finite_indices)
    status = 'comparable' if len(finite_indices) >= 2 else 'no_competitor'

    # Shift raw forward scores by best_forward before adding log weights, then
    # shift by the maximum weighted offset before exponentiation so log
    # posteriors stay accurate even at large negative log-likelihoods.
    weighted_offsets = {
        i: (raw_scores[i] - best_forward) + log_weights[i]
        for i in finite_indices
    }
    max_idx = max(finite_indices, key=weighted_offsets.__getitem__)
    max_weighted = weighted_offsets[max_idx]
    shifted = {i: weighted_offsets[i] - max_weighted for i in finite_indices}
    other_mass = math.fsum(math.exp(shifted[i]) for i in finite_indices if i != max_idx)
    log_normalizer = math.log1p(other_mass)

    normalized = []
    for i, c in enumerate(items):
        score = raw_scores[i]
        if score is None:
            normalized.append({
                **c,
                'forward_log_score': None,
                'delta_from_best': None,
                'relative_probability': 0.0,
                'forward_log_score_delta_per_frame': None,
                'candidate_forward_gop': None,
                'gop': None,
            })
        else:
            delta = score - best_forward
            prob = math.exp(shifted[i] - log_normalizer)
            delta_per_frame = delta / frame_count if status == 'comparable' and frame_count > 0 else None
            normalized.append({
                **c,
                'forward_log_score': score,
                'delta_from_best': delta,
                'relative_probability': prob,
                'forward_log_score_delta_per_frame': delta_per_frame,
                'candidate_forward_gop': delta_per_frame,
                'gop': delta_per_frame,
            })

    return dict(
        frame_count=frame_count,
        candidate_weighting=weighting,
        comparison_status=status,
        candidates=normalized,
    )


def _score_candidates(candidates, hmms, columns, frames, *, candidate_weighting='uniform'):
    weighting = _validate_candidate_weighting(candidate_weighting)
    scored = []
    for variant, (final, edges) in zip(candidates, hmms, strict=True):
        arcs = [(s, d, pos, columns[pdf] if pdf >= 0 else -1, w) for s, d, pos, pdf, w in edges]
        score = forward_score(arcs, final, frames)
        scored.append(dict(
            phones=list(variant.phones),
            prior=variant.prior,
            forward_log_score=score if math.isfinite(score) else None,
        ))
    return normalize_candidate_scores(scored, len(frames), candidate_weighting=weighting)


def _rank_candidates(candidates, hmms, columns, frames, *, candidate_weighting='uniform'):
    return _score_candidates(
        candidates, hmms, columns, frames, candidate_weighting=candidate_weighting,
    )['candidates']


def _score_phone(bank, variant, index, context, alternatives, features, *, columns=None, raw_frames=None):
    left = variant.ids[index - 1] if index else context[0]
    right = variant.ids[index + 1] if index + 1 < len(variant.ids) else context[1]
    choices = []
    hmms = []
    for name in dict.fromkeys([variant.phones[index], *(alternatives or ())]):
        if name == variant.phones[index]:
            phone_id = variant.ids[index]
        else:
            phones = list(variant.phones)
            phones[index] = name
            # Keep the phone's original word-position suffix when the model uses one.
            phone_id = bank.candidate(tuple(phones), 1.).ids[index]
        choice = Candidate((name,), 1.0, (phone_id,))
        choices.append(choice)
        hmms.append(bank.hmm.compile(choice.ids, left, right))
    pdfs = sorted({pdf for _, arcs in hmms for _, _, _, pdf, _ in arcs if pdf >= 0})
    if columns is not None and raw_frames is not None and all(pdf in columns for pdf in pdfs):
        score_columns, frames = columns, raw_frames
    else:
        score_columns = {pdf: i for i, pdf in enumerate(pdfs)}
        feature_rows = features.tolist() if hasattr(features, 'tolist') else list(features)
        frames = bank.hmm.scores(feature_rows, pdfs)
    # Phone candidates have no supplied priors, so phones are always weighted uniformly.
    return _score_candidates(
        choices, hmms, score_columns, frames, candidate_weighting='uniform',
    )


_DEFAULT_G2P = object()


def _resolve_dictionary_path(lang, model_path, dictionaries):
    explicit = (dictionaries or {}).get(lang)
    if explicit is not None:
        return Path(explicit).resolve()
    sibling = Path(model_path).with_suffix('.dict')
    if sibling.is_file():
        return sibling.resolve()
    try:
        from montreal_forced_aligner.models import DictionaryModel
    except ImportError:
        return sibling.resolve()
    dictionary_id = DICTIONARY_IDS.get(sibling.stem, sibling.stem)
    pretrained = DictionaryModel.get_pretrained_path(dictionary_id)
    if pretrained is not None:
        return Path(pretrained).resolve()
    return sibling.resolve()




def _missing_symbol(phones, exc):
    missing = exc.__cause__.args[0] if isinstance(exc.__cause__, KeyError) and exc.__cause__.args else None
    if isinstance(missing, str):
        if missing in phones:
            return missing
        if missing.endswith(('_B', '_I', '_E', '_S')) and missing[:-2] in phones:
            return missing[:-2]
        return missing
    return None


def _validated_candidate(bank, phones, prior, *, lang, word, model_name, source):
    try:
        return bank.candidate(phones, prior)
    except ValueError as exc:
        symbol = _missing_symbol(phones, exc)
        detail = f'symbol {symbol!r} not in model {model_name!r}' if symbol is not None else f'model {model_name!r}'
        raise ValueError(
            f'[{lang}] ({source}) word {word!r}: {detail} (phones={phones!r}; {exc})'
        ) from exc


def _resolve_recording_variants(words, banks, entries, entry_sources, g2p_config,
                                model_paths, model_keys, span_cache):
    variants = [None] * len(words)
    sources = [None] * len(words)

    for lang, start, end, ordered_words in contiguous_external_spans(words, g2p_config):
        engine = g2p_config.engine_for(lang)
        voice = g2p_config.voice_for(lang)
        model_path = model_paths.get(lang)
        model_name = model_path.name if model_path is not None else lang
        model_key = model_keys.get(lang, id(banks[lang]))
        cache_key = (lang, engine, voice, model_key, tuple(ordered_words))
        candidates = span_cache.get(cache_key)
        if candidates is None:
            predicted = predict_span_phones(engine, lang, ordered_words, voice=voice)
            candidates = [
                _validated_candidate(banks[lang], phones, 1.0, lang=lang, word=word,
                                     model_name=model_name, source=engine)
                for word, phones in zip(ordered_words, predicted, strict=True)
            ]
            span_cache[cache_key] = candidates
        for offset, candidate in enumerate(candidates):
            variants[start + offset] = [candidate]
            sources[start + offset] = engine

    for i, token in enumerate(words):
        if variants[i] is not None:
            continue
        lang, word = token['lang'], token['word']
        model_path = model_paths.get(lang)
        model_name = model_path.name if model_path is not None else lang
        if 'pronunciations' in token:
            # Deduplicate identical explicit pronunciations in first-seen order
            # so duplicate entries cannot distort candidate normalization.
            prons = {tuple(s.split()): 1.0 for s in token['pronunciations']}
            source = 'explicit'
        else:
            key = word.lower()
            prons = entries.get(lang, {}).get(key, {})
            source = entry_sources.get(lang, {}).get(key, 'dictionary')
            if not prons:
                raise ValueError(f'token {i} ({lang}): {word!r} missing from dictionary; supply pronunciations')
        variants[i] = [
            _validated_candidate(banks[lang], p, prior, lang=lang, word=word,
                                 model_name=model_name, source=source)
            for p, prior in prons.items()
        ]
        sources[i] = source

    return variants, sources


@contextmanager
def alignment_session(words, models, dictionaries=None, *, generate_oovs=_DEFAULT_G2P,
                      g2p_engine=None, g2p_engines=None, g2p_voices=None, g2p_models=None,
                      cache_spans=True, hmm_cache=None):
    """Keep models open. Disable cache_spans for unrelated requests in long-lived services.

    Pass the same HmmCache to separate sessions to reuse frozen native weights.
    """
    _validate(words)
    languages = sorted({w['lang'] for w in words})
    missing = sorted(set(languages) - models.keys())
    if missing:
        raise ValueError('no acoustic model configured for language: ' + ', '.join(missing))
    config = build_g2p_config(g2p_engine=g2p_engine, g2p_engines=g2p_engines,
                              g2p_voices=g2p_voices, g2p_models=g2p_models)
    config.validate_for_tags(languages, allowed_tags=models.keys())

    mfa_languages = [lang for lang in languages if not config.is_external(lang)]
    dict_paths = {}
    wanted = defaultdict(set)
    tag_words = defaultdict(set)
    for token in words:
        lang = token['lang']
        if 'pronunciations' not in token and not config.is_external(lang):
            if lang not in dict_paths:
                dict_paths[lang] = _resolve_dictionary_path(lang, models[lang], dictionaries)
            word = token['word'].lower()
            wanted[dict_paths[lang]].add(word)
            tag_words[lang].add(word)
    lexicons = {path: _dictionary(path, vocab) for path, vocab in wanted.items()}
    entries = {lang: dict(lexicons.get(dict_paths[lang], {})) for lang in mfa_languages if lang in dict_paths}
    entry_sources = {lang: {w: 'dictionary' for w in entries[lang]} for lang in entries}

    oov_generator = generate_oovs
    if oov_generator is _DEFAULT_G2P:
        oov_generator = partial(generate_mfa_oovs, models=models, overrides=config.mfa_models)
    if oov_generator is not None:
        for lang in mfa_languages:
            missing_words = sorted(tag_words[lang] - entries.get(lang, {}).keys())
            if missing_words:
                # Two tags may share a dictionary and use different G2P models.
                generated = oov_generator(lang, missing_words)
                entries[lang] = {**entries.get(lang, {}), **generated}
                sources = entry_sources.setdefault(lang, {})
                for w in generated:
                    if w not in sources:
                        sources[w] = 'mfa'

    model_paths = {lang: Path(models[lang]) for lang in languages}
    model_keys = {lang: path.resolve() for lang, path in model_paths.items()}
    span_cache = {} if cache_spans else None
    phone_model_cache = {}
    with tempfile.TemporaryDirectory() as staging:
        loaded = {}
        banks = {}
        for lang in languages:
            path = model_paths[lang]
            key = model_keys[lang]
            if key not in loaded:
                options = {} if hmm_cache is None else {'hmm_cache': hmm_cache}
                loaded[key] = LanguageModel(path, Path(staging) / str(len(loaded)), **options)
            banks[lang] = loaded[key]
        yield partial(_align_recording, language_models=banks, entries=entries,
                      entry_sources=entry_sources, g2p_config=config,
                      model_paths=model_paths, model_keys=model_keys, span_cache=span_cache,
                      phone_model_cache=phone_model_cache)


def align_words(audio, words, models, dictionaries=None, *, acoustic_scale=0.1, en_frame_bias=0.0,
                score_candidates=True, candidate_weighting='uniform', g2p_engine=None,
                g2p_engines=None, g2p_voices=None, g2p_models=None, generate_oovs=_DEFAULT_G2P,
                include_ipa=False, detect_quiet_pauses=False, trim_cmvn=False, acoustic_threads=None):
    """Align tagged words using language-keyed MFA archives, optionally scoring candidates.

    With ``trim_cmvn=True``, quiet edges are excluded from normalization
    statistics only. The decoder retains the original recording timeline.

    Set ``acoustic_threads`` to 1–32 for monolingual timing only. The
    native path retains exact search and requires candidate scoring, frame
    bias and quiet-pause weighting to be off. None keeps the general path.

    When ``score_candidates=True``, each aligned word and aligned phone receives
    fixed-interval candidate scores over its supplied competitor set (declared or
    dictionary word pronunciations; aligned phone plus any declared
    ``phone_alternatives``). ``candidate_weighting`` selects ``'uniform'`` or
    stored pronunciation ``'prior'`` weighting for words; phones always use
    ``'uniform'`` weighting because phone priors are not supplied. Candidate
    ``relative_probability`` is relative to the supplied competitor set and is
    not a calibrated pronunciation accuracy probability.
    """
    candidate_weighting = _validate_candidate_weighting(candidate_weighting)
    with alignment_session(words, models, dictionaries, generate_oovs=generate_oovs,
                           g2p_engine=g2p_engine, g2p_engines=g2p_engines,
                           g2p_voices=g2p_voices, g2p_models=g2p_models) as align:
        kwargs = dict(acoustic_scale=acoustic_scale, en_frame_bias=en_frame_bias,
                      score_candidates=score_candidates)
        if candidate_weighting != 'uniform':
            kwargs['candidate_weighting'] = candidate_weighting
        if include_ipa:
            kwargs['include_ipa'] = True
        if acoustic_threads is not None:
            kwargs['acoustic_threads'] = acoustic_threads
        if trim_cmvn:
            kwargs['trim_cmvn'] = True
        if detect_quiet_pauses:
            kwargs['detect_quiet_pauses'] = True
        return align(audio, words, **kwargs)


def _resolve_bank_phone_model(bank, cache=None):
    key = id(bank)
    if cache is not None and key in cache:
        return cache[key]
    resolver = getattr(bank, 'resolve_phone_model', None)
    if callable(resolver):
        model_id = resolver()
    else:
        symbols = getattr(bank, 'symbols', None)
        if symbols is None:
            model_id = None
        else:
            from . import ipa

            model_id = ipa.resolve_phone_model(symbols)
    if cache is not None:
        cache[key] = model_id
    return model_id


def _attach_ipa(result, phone_models):
    """Attach optional model-specific IPA display fields once after alignment.

    Each aligned word retains ``lang`` and raw ``phones`` and gains
    ``phone_model`` (the canonical stock inventory ID, or ``None`` when there
    is no exact stock inventory match). Each phone gains ``ipa`` from
    :func:`kaldi_rust.ipa.phone_to_ipa` (NFC string or ``None`` for silence
    ``sil``, special symbols such as ``spn``/``<eps>``, unknown phones, or
    unmatched acoustic models). Inter-word ``silence`` entries and all
    frame/time intervals are left untouched.
    """
    from .ipa import STOCK_MODELS, phone_to_ipa

    for word in result['words']:
        raw_model = phone_models[word['lang']]
        model_name = raw_model if isinstance(raw_model, str) and raw_model in STOCK_MODELS else None
        word['phone_model'] = model_name
        for phone in word['phones']:
            phone['ipa'] = phone_to_ipa(model_name, phone['phone'])
    return result


def _viterbi_scores(raw, columns, banks, *, en_frame_bias=0.0):
    snips = set()
    for lang in {lang for lang, _ in columns}:
        opts = getattr(getattr(banks[lang], "archive", None), "mfcc_options", {}) or {}
        snip = opts.get("snip_edges")
        if snip is not None:
            snips.add(bool(snip))
    mixed = snips == {False, True}
    en_cols = [col for (lang, _), col in columns.items() if lang == "en"] if en_frame_bias else []
    if not mixed and not en_cols:
        return raw
    # Keep raw acoustics unchanged so candidate scoring uses uncentered scores.
    scores = raw.copy()
    if mixed:
        import numpy as np

        by_bank: dict[int, list[int]] = {}
        for (lang, _), col in columns.items():
            by_bank.setdefault(id(banks[lang]), []).append(col)
        for cols in by_bank.values():
            best = np.max(scores[:, cols], axis=1)
            finite = best[np.isfinite(best)]
            if finite.size:
                scores[:, cols] -= float(np.median(finite))
    if en_cols:
        scores[:, en_cols] += en_frame_bias
    return scores


def _quiet_pause_scores(joint, wave, frame_shift, graph, *, acoustic_scale):
    import numpy as np

    if not math.isfinite(acoustic_scale) or acoustic_scale <= 0:
        raise ValueError('expected a positive finite acoustic scale')
    if joint.ndim != 2 or joint.size == 0 or not math.isfinite(frame_shift) or frame_shift <= 0:
        return joint
    pause_cols = set()
    word_cols = set()
    for col, label in zip(graph.pdf_columns, graph.labels, strict=True):
        (pause_cols if label.word is None else word_cols).add(col)
    silence_cols = np.asarray(sorted(pause_cols - word_cols), dtype=np.intp)
    if silence_cols.size == 0:
        return joint
    samples = np.asarray(wave, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        return joint
    n_frames = joint.shape[0]
    edges = np.clip(
        np.round(np.arange(n_frames + 1, dtype=np.float64) * frame_shift * 16000.0).astype(np.int64),
        0, len(samples),
    )
    starts, ends = edges[:-1], edges[1:]
    widths = ends - starts
    valid = widths > 0
    if not np.any(valid):
        return joint
    cumsum = np.empty(len(samples) + 1, dtype=np.float64)
    cumsum[0] = 0.0
    np.cumsum(samples * samples, out=cumsum[1:])
    energy = (cumsum[ends[valid]] - cumsum[starts[valid]]) / widths[valid]
    db = 10.0 * np.log10(np.maximum(energy, 1e-12))
    threshold = min(float(np.percentile(db, 10)) + 6.0, float(np.percentile(db, 95)) - 27.0)
    quiet = np.zeros(n_frames, dtype=bool)
    quiet[valid] = db < threshold
    changes = np.diff(np.pad(quiet.astype(np.int8), 1))
    run_starts = np.flatnonzero(changes == 1)
    run_ends = np.flatnonzero(changes == -1)
    keep = (run_ends - run_starts) * frame_shift >= 0.20 - 1e-12
    if not np.any(keep):
        return joint
    mask = np.zeros(n_frames, dtype=bool)
    for start, end in zip(run_starts[keep], run_ends[keep]):
        mask[start:end] = True
    quiet_rows = np.flatnonzero(mask)
    best_all = np.max(joint[quiet_rows], axis=1)
    best_sil = np.max(joint[quiet_rows[:, None], silence_cols], axis=1)
    eligible = np.isfinite(best_all) & np.isfinite(best_sil)
    if not np.any(eligible):
        return joint
    bonus = np.maximum(0.0, best_all[eligible] - best_sil[eligible] + math.log(2.0) / acoustic_scale)
    finite_bonus = np.isfinite(bonus)
    if not np.any(finite_bonus):
        return joint
    rows = quiet_rows[eligible][finite_bonus]
    scores = joint.astype(np.float64, copy=True)
    scores[rows[:, None], silence_cols] += bonus[finite_bonus, None]
    return scores


def _align_recording(audio, words, *, language_models, entries, entry_sources=None,
                     g2p_config=None, model_paths=None, model_keys=None, span_cache=None,
                     phone_model_cache=None, acoustic_scale=0.1, en_frame_bias=0.0,
                     score_candidates=True, candidate_weighting='uniform',
                     include_ipa=False, detect_quiet_pauses=False, trim_cmvn=False, acoustic_threads=None):
    if not math.isfinite(acoustic_scale) or acoustic_scale <= 0 or not math.isfinite(en_frame_bias):
        raise ValueError('expected a positive finite acoustic scale and finite English frame bias')
    candidate_weighting = _validate_candidate_weighting(candidate_weighting)
    _validate(words)
    missing = sorted({w['lang'] for w in words} - language_models.keys())
    if missing:
        raise ValueError('no acoustic model configured for language: ' + ', '.join(missing))
    banks = {lang: language_models[lang] for lang in sorted({w['lang'] for w in words})}
    if acoustic_threads is not None:
        if type(acoustic_threads) is not int or not 1 <= acoustic_threads <= 32:
            raise ValueError('acoustic_threads must be an integer from 1 to 32')
        if len(banks) != 1 or score_candidates or en_frame_bias or detect_quiet_pauses:
            raise ValueError('acoustic_threads requires monolingual timing without candidate scoring or score adjustments')
    variants, sources = _resolve_recording_variants(
        words, banks, entries, entry_sources or {}, g2p_config or G2PConfig(),
        model_paths or {}, model_keys or {}, span_cache if span_cache is not None else {},
    )
    from kalpy.data import Segment
    segment = audio if isinstance(audio, Segment) else Segment(Path(audio))

    silence_prons = {l: bank.candidate((bank.silence,), 1.0, silence=True) for l, bank in banks.items()}
    graph = JointGraph(words, variants, silence_prons, banks)

    options = {'trim_cmvn': True} if trim_cmvn else {}
    fst = '\n'.join(graph.lines)
    if acoustic_threads is not None:
        lang, bank = next(iter(banks.items()))
        _, frame_shift, features = _acoustics(segment, graph, banks, retain_features=False,
                                              features_only=True, **options)
        # JointGraph assigns columns in insertion order. Preserve this mapping.
        matrix = features[lang]
        args = ([pdf for _, pdf in graph.columns], fst, graph.pdf_columns, acoustic_scale, acoustic_threads)
        if hasattr(bank.hmm, 'align_buffer'):
            # One immutable native-endian copy before the decoder releases the GIL.
            data = matrix.astype('=f4', copy=False).tobytes()
            path, total = bank.hmm.align_buffer(data, matrix.shape[1], *args)
        else:
            path, total = bank.hmm.align_frames(matrix.tolist(), *args)
    else:
        raw, frame_shift, features = _acoustics(segment, graph, banks, retain_features=score_candidates, **options)
        joint = _viterbi_scores(raw, graph.columns, banks, en_frame_bias=en_frame_bias)
        if detect_quiet_pauses:
            joint = _quiet_pause_scores(joint, segment.wave, frame_shift, graph,
                                        acoustic_scale=acoustic_scale)
        path, total = _native.viterbi_align(fst, graph.pdf_columns, joint.tolist(),
                                           acoustic_scale=acoustic_scale, beam=math.inf)
    duration = float(segment.end)

    def interval(start, end):
        return dict(start_frame=start, end_frame=end, start=min(start * frame_shift, duration),
                    end=min(end * frame_shift, duration))

    columns_by_lang = defaultdict(dict)
    if score_candidates:
        for (lang_key, pdf), col in graph.columns.items():
            columns_by_lang[lang_key][pdf] = col

    aligned = []
    silence = []
    cursor = 0
    for word_idx, group in groupby((graph.labels[label - 1] for label in path), key=lambda label: label.word):
        labels = list(group)
        end = cursor + len(labels)
        if word_idx is None:
            silence.append(dict(lang=labels[0].lang, **interval(cursor, end)))
        else:
            token = words[word_idx]
            lang = token['lang']
            phone_start = cursor
            phones = []
            selected = variants[word_idx][labels[0].candidate]
            context = labels[0].context
            columns = columns_by_lang[lang] if score_candidates else None
            lang_features = features[lang] if score_candidates else None
            for pos, frames in groupby(labels, key=lambda label: label.position):
                phone_end = phone_start + sum(1 for _ in frames)
                name = selected.phones[pos]
                phone = dict(phone=name, **interval(phone_start, phone_end))
                if score_candidates:
                    alternatives = token.get('phone_alternatives', {}).get(name) or ()
                    phone.update(_score_phone(
                        banks[lang], selected, pos, context, alternatives,
                        lang_features[phone_start:phone_end],
                        columns=columns, raw_frames=raw[phone_start:phone_end],
                    ))
                phones.append(phone)
                phone_start = phone_end
            word = dict(word=token['word'], lang=lang, **interval(cursor, end), phones=phones,
                        pronunciation_source=sources[word_idx])
            if score_candidates:
                choices = variants[word_idx]
                hmms = [graph.hmms[lang, v.ids, context] for v in choices]
                word.update(
                    aligned_candidate=labels[0].candidate,
                    **_score_candidates(
                        choices, hmms, columns, raw[cursor:end],
                        candidate_weighting=candidate_weighting,
                    ),
                )
            aligned.append(word)
        cursor = end
    result = dict(duration=duration, frame_shift=frame_shift, frames=len(path), words=aligned, silence=silence)
    if score_candidates:
        result.update(viterbi_score=total, acoustic_scale=acoustic_scale, en_frame_bias=en_frame_bias)
    if include_ipa:
        cache = {} if phone_model_cache is None else phone_model_cache
        phone_models = {
            lang: _resolve_bank_phone_model(bank, cache)
            for lang, bank in banks.items()
        }
        _attach_ipa(result, phone_models)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path)
    parser.add_argument('transcript', type=Path, help='UTF-8 JSON array of tagged words')
    parser.add_argument('output', type=Path, help='output alignment and candidate scores (JSON)')
    for lang in ('ko', 'en'):
        parser.add_argument(f'--{lang}-model', required=True, type=Path)
        parser.add_argument(f'--{lang}-dict', type=Path, help='defaults to a .dict file beside the model')
    parser.add_argument('--acoustic-scale', type=float, default=0.1)
    parser.add_argument('--en-frame-bias', type=float, default=0.,
                        help='additive English frame bias before acoustic scaling in joint alignment')
    parser.add_argument('--g2p', action='append', default=[], metavar='LANG=PATH',
                        help='override the installed MFA G2P model for missing words in this tag')
    parser.add_argument('--g2p-engine', action='append', default=[], metavar='ENGINE|LANG=ENGINE[,...]',
                        help='G2P engine globally (NAME), per tag (LANG=NAME), or comma-separated list '
                             '(repeatable; e.g. ko=g2pk2,en=mfa): mfa, espeak-ng, g2pk2, epitran, g2p_en')
    parser.add_argument('--g2p-voice', action='append', default=[], metavar='LANG=VOICE',
                        help='override the external G2P voice or language/script code for this tag')
    parser.add_argument('--ipa', action='store_true',
                        help='include optional model-specific IPA phone labels in JSON output')
    parser.add_argument('--trim-cmvn', action='store_true',
                        help='exclude quiet edges from CMVN statistics while decoding the full recording')
    parser.add_argument('--detect-quiet-pauses', action='store_true',
                        help='prefer silence during sustained low-energy audio pauses')
    parser.add_argument(
        '--candidate-weighting',
        choices=CANDIDATE_WEIGHTINGS,
        default=None,
        help='word candidate weighting for relative_probability within the supplied candidate set '
             '(uniform or prior; default: uniform; phone candidates always use uniform weighting; '
             'relative_probability is not a calibrated accuracy probability)',
    )
    args = parser.parse_args(argv)
    try:
        default_engine, engine_overrides = parse_g2p_engines(args.g2p_engine)
        voice_overrides = parse_g2p_voices(args.g2p_voice)
        g2p_models = parse_tag_paths(args.g2p)
        g2p_config = build_g2p_config(
            g2p_engine=default_engine,
            g2p_engines=engine_overrides,
            g2p_voices=voice_overrides,
            g2p_models=g2p_models,
        )
    except ValueError as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    from .mfa_runtime import use_cli_runtime
    import sys
    use_cli_runtime('kaldi_rust.codeswitch', sys.argv[1:] if argv is None else argv)
    try:
        align_kwargs = dict(acoustic_scale=args.acoustic_scale, en_frame_bias=args.en_frame_bias,
                            g2p_engine=g2p_config)
        if args.candidate_weighting is not None:
            align_kwargs['candidate_weighting'] = args.candidate_weighting
        if args.ipa:
            align_kwargs['include_ipa'] = True
        if args.trim_cmvn:
            align_kwargs['trim_cmvn'] = True
        if args.detect_quiet_pauses:
            align_kwargs['detect_quiet_pauses'] = True
        result = align_words(args.audio, json.loads(args.transcript.read_text(encoding='utf8')),
                             dict(ko=args.ko_model, en=args.en_model),
                             dict(ko=args.ko_dict, en=args.en_dict), **align_kwargs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
            tmp = Path(staging) / 'alignment.json'
            tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
            tmp.replace(args.output)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
