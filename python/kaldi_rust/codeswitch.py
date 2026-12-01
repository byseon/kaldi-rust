"""Joint multilingual GMM-HMM alignment and optional fixed-interval pronunciation scoring."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import groupby, product
import json
import math
from pathlib import Path
from typing import NamedTuple
import tempfile

from . import _native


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
            if word not in wanted:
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



class LanguageModel:
    def __init__(self, path, root):
        from montreal_forced_aligner.models import AcousticModel

        self.archive = AcousticModel(Path(path), root_directory=root)
        self.archive.validate_directory()
        self.params = self.archive.parameters
        self.silence = self.params['optional_silence_phone']
        table = (self.archive.directory / 'phones.txt').read_text(encoding='utf8')
        self.symbols = {name: int(idx) for name, idx in (line.split() for line in table.splitlines() if line)}
        self.hmm = _native._PronunciationHmm(self.archive.tree_path.read_bytes(),
                                             self.archive.alignment_model_path.read_bytes())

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


def _acoustics(segment, graph, banks, *, retain_features):
    import numpy as np
    from kalpy.utterance import Utterance

    raw = None
    reference_grid = None
    features_by_language = {}
    for lang, bank in banks.items():
        opts = bank.archive.mfcc_options
        grid = (opts['frame_shift'], opts['frame_length'] if opts['snip_edges'] else None)
        if reference_grid is not None and grid != reference_grid:
            raise ValueError('models must use the same frame shift and time origin')
        reference_grid = grid
        features = Utterance(segment, '').generate_features(bank.archive).numpy()
        if retain_features:
            features_by_language[lang] = features
        if raw is None:
            raw = np.empty((len(features), len(graph.columns)), dtype=np.float64)
        if not len(features) or len(features) != len(raw):
            raise ValueError('models must produce nonempty features on the same frame grid')
        pdfs = [pdf for l, pdf in graph.columns if l == lang]
        columns = [graph.columns[lang, pdf] for pdf in pdfs]
        raw[:, columns] = bank.hmm.scores(features.tolist(), pdfs)

    return raw, reference_grid[0] / 1000, features_by_language


def _rank_candidates(candidates, hmms, columns, frames):
    scored = []
    for variant, (final, edges) in zip(candidates, hmms, strict=True):
        arcs = [(s, d, pos, columns[pdf] if pdf >= 0 else -1, w) for s, d, pos, pdf, w in edges]
        score = forward_score(arcs, final, frames)
        scored.append(dict(phones=list(variant.phones), prior=variant.prior,
                           forward_log_score=score if math.isfinite(score) else None))
    best = max(c['forward_log_score'] for c in scored if c['forward_log_score'] is not None)
    for c in scored:
        score = c['forward_log_score']
        c['delta_from_best'] = None if score is None else score - best
    return scored


def _score_phone(bank, variant, index, context, alternatives, features):
    left = variant.ids[index - 1] if index else context[0]
    right = variant.ids[index + 1] if index + 1 < len(variant.ids) else context[1]
    choices = []
    hmms = []
    for name in dict.fromkeys([variant.phones[index], *alternatives]):
        phones = list(variant.phones)
        phones[index] = name
        # Keep the phone's original word-position suffix when the model uses one.
        phone_id = bank.candidate(tuple(phones), 1.).ids[index]
        choice = Candidate((name,), 1.0, (phone_id,))
        choices.append(choice)
        hmms.append(bank.hmm.compile(choice.ids, left, right))
    pdfs = sorted({pdf for _, arcs in hmms for _, _, _, pdf, _ in arcs if pdf >= 0})
    frames = bank.hmm.scores(features.tolist(), pdfs)
    return _rank_candidates(choices, hmms, {pdf: i for i, pdf in enumerate(pdfs)}, frames)


@contextmanager
def alignment_session(words, models, dictionaries=None, *, generate_oovs=None):
    """Keep models and needed lexicon entries open for the supplied vocabulary."""
    _validate(words)
    languages = sorted({w['lang'] for w in words})
    missing = sorted(set(languages) - models.keys())
    if missing:
        raise ValueError('no acoustic model configured for language: ' + ', '.join(missing))
    dict_paths = {lang: Path((dictionaries or {}).get(lang) or Path(models[lang]).with_suffix('.dict')).resolve()
                  for lang in languages}
    wanted = defaultdict(set)
    tag_words = defaultdict(set)
    for token in words:
        if 'pronunciations' not in token:
            lang, word = token['lang'], token['word'].lower()
            wanted[dict_paths[lang]].add(word)
            tag_words[lang].add(word)
    lexicons = {path: _dictionary(path, vocab) for path, vocab in wanted.items()}
    entries = {lang: lexicons.get(path, {}) for lang, path in dict_paths.items()}
    if generate_oovs is not None:
        for lang in languages:
            missing = sorted(tag_words[lang] - entries[lang].keys())
            if missing:
                # Two tags may share a dictionary and use different G2P models.
                entries[lang] = {**entries[lang], **generate_oovs(lang, missing)}
    with tempfile.TemporaryDirectory() as staging:
        loaded = {}
        banks = {}
        for lang in languages:
            path = Path(models[lang])
            key = path.resolve()
            if key not in loaded:
                loaded[key] = LanguageModel(path, Path(staging) / str(len(loaded)))
            banks[lang] = loaded[key]
        yield partial(_align_recording, language_models=banks, entries=entries)


def align_words(audio, words, models, dictionaries=None, *, acoustic_scale=0.1, en_frame_bias=0.0,
                score_candidates=True):
    """Align tagged words using language-keyed MFA archives, optionally scoring candidates."""
    with alignment_session(words, models, dictionaries) as align:
        return align(audio, words, acoustic_scale=acoustic_scale, en_frame_bias=en_frame_bias,
                     score_candidates=score_candidates)


def _align_recording(audio, words, *, language_models, entries, acoustic_scale=0.1,
                     en_frame_bias=0.0, score_candidates=True):
    from kalpy.data import Segment

    if not math.isfinite(acoustic_scale) or acoustic_scale <= 0 or not math.isfinite(en_frame_bias):
        raise ValueError('expected a positive finite acoustic scale and finite English frame bias')
    banks = {lang: language_models[lang] for lang in sorted({w['lang'] for w in words})}
    segment = Segment(Path(audio))
    variants = []
    for i, token in enumerate(words):
        lang, word = token['lang'], token['word']
        prons = entries[lang].get(word.lower(), {})
        if 'pronunciations' in token:
            prons = {tuple(s.split()): 1. for s in token['pronunciations']}
        if not prons:
            raise ValueError(f'token {i} ({lang}): {word!r} missing from dictionary; supply pronunciations')
        variants.append([banks[lang].candidate(p, prior) for p, prior in prons.items()])

    silence_prons = {l: bank.candidate((bank.silence,), 1.0, silence=True) for l, bank in banks.items()}
    graph = JointGraph(words, variants, silence_prons, banks)

    raw, frame_shift, features = _acoustics(segment, graph, banks, retain_features=score_candidates)
    joint = raw
    if en_frame_bias:
        joint = raw.copy()
        joint[:, [col for (l, _), col in graph.columns.items() if l == 'en']] += en_frame_bias
    fst = '\n'.join(graph.lines)
    path, total = _native.viterbi_align(fst, graph.pdf_columns, joint.tolist(),
                                       acoustic_scale=acoustic_scale, beam=math.inf)
    duration = float(segment.end)

    def interval(start, end):
        return dict(start_frame=start, end_frame=end, start=min(start * frame_shift, duration),
                    end=min(end * frame_shift, duration))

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
            for pos, frames in groupby(labels, key=lambda label: label.position):
                phone_end = phone_start + sum(1 for _ in frames)
                name = selected.phones[pos]
                phone = dict(phone=name, **interval(phone_start, phone_end))
                alternatives = token.get('phone_alternatives', {}).get(name)
                if score_candidates and alternatives:
                    phone['candidates'] = _score_phone(banks[lang], selected, pos, context, alternatives,
                                                       features[lang][phone_start:phone_end])
                phones.append(phone)
                phone_start = phone_end
            word = dict(word=token['word'], lang=lang, **interval(cursor, end), phones=phones)
            if score_candidates:
                choices = variants[word_idx]
                hmms = [graph.hmms[lang, v.ids, context] for v in choices]
                columns = {pdf: col for (l, pdf), col in graph.columns.items() if l == lang}
                word.update(aligned_candidate=labels[0].candidate,
                            candidates=_rank_candidates(choices, hmms, columns, raw[cursor:end]))
            aligned.append(word)
        cursor = end
    result = dict(duration=duration, frame_shift=frame_shift, frames=len(path), words=aligned, silence=silence)
    if score_candidates:
        result.update(viterbi_score=total, acoustic_scale=acoustic_scale, en_frame_bias=en_frame_bias)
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
    args = parser.parse_args(argv)
    from .mfa_runtime import use_cli_runtime
    import sys
    use_cli_runtime('kaldi_rust.codeswitch', sys.argv[1:] if argv is None else argv)
    try:
        result = align_words(args.audio, json.loads(args.transcript.read_text(encoding='utf8')),
                             dict(ko=args.ko_model, en=args.en_model),
                             dict(ko=args.ko_dict, en=args.en_dict), acoustic_scale=args.acoustic_scale,
                             en_frame_bias=args.en_frame_bias)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
            tmp = Path(staging) / 'alignment.json'
            tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
            tmp.replace(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
