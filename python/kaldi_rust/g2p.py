"""G2P engine configuration, external span dispatch, and MFA OOV generation."""
from collections.abc import Mapping
from dataclasses import dataclass, field
import importlib
from pathlib import Path
import re
import sys
import tempfile


# Model keys can name a language, dialect, or a particular acoustic inventory.
LANG = r'[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*'

DEFAULT_ENGINE = 'mfa'
EXTERNAL_ENGINES = ('espeak-ng', 'g2pk2', 'epitran', 'g2p_en', 'g2p_en_variants')
VALID_ENGINES = (DEFAULT_ENGINE, *EXTERNAL_ENGINES)
PRONUNCIATION_SOURCES = ('explicit', 'dictionary', *VALID_ENGINES)
DICTIONARY_IDS = {'mandarin_mfa': 'mandarin_china_mfa'}

ENGINE_EXTRAS = {
    'espeak-ng': 'g2p-espeak',
    'g2pk2': 'g2p-korean',
    'epitran': 'g2p-epitran',
    'g2p_en': 'g2p-english',
    'g2p_en_variants': 'g2p-english',
}
ENGINE_MODULES = {
    'espeak-ng': 'g2p_espeak',
    'g2pk2': 'g2p_korean',
    'epitran': 'g2p_epitran',
    'g2p_en': 'g2p_english',
    'g2p_en_variants': 'g2p_english',
}


@dataclass(frozen=True)
class G2PConfig:
    default_engine: str = DEFAULT_ENGINE
    engines: dict[str, str] = field(default_factory=dict)
    voices: dict[str, str] = field(default_factory=dict)
    mfa_models: dict[str, Path] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.default_engine, str) or self.default_engine not in VALID_ENGINES:
            raise ValueError(
                f'unsupported G2P engine {self.default_engine!r}; expected one of: {", ".join(VALID_ENGINES)}'
            )
        if not isinstance(self.engines, Mapping):
            raise ValueError('g2p_engines must be a mapping from language tag to engine name')
        normalized_engines = {}
        for tag, engine in self.engines.items():
            if not isinstance(tag, str) or not re.fullmatch(LANG, tag):
                raise ValueError(f'invalid language key {tag!r} in G2P engines')
            if not isinstance(engine, str) or engine not in VALID_ENGINES:
                raise ValueError(
                    f'[{tag}] unsupported G2P engine {engine!r}; expected one of: {", ".join(VALID_ENGINES)}'
                )
            normalized_engines[tag] = engine

        if not isinstance(self.voices, Mapping):
            raise ValueError('g2p_voices must be a mapping from language tag to voice name')
        normalized_voices = {}
        for tag, voice in self.voices.items():
            if not isinstance(tag, str) or not re.fullmatch(LANG, tag):
                raise ValueError(f'invalid language key {tag!r} in G2P voices')
            if not isinstance(voice, str) or not voice.strip():
                raise ValueError(f'[{tag}] G2P voice must be a nonempty string, got {voice!r}')
            normalized_voices[tag] = voice.strip()

        if not isinstance(self.mfa_models, Mapping):
            raise ValueError('g2p_models must be a mapping from language tag to model path')
        normalized_models = {}
        for tag, path in self.mfa_models.items():
            if not isinstance(tag, str) or not re.fullmatch(LANG, tag):
                raise ValueError(f'invalid language key {tag!r} in G2P models')
            if path is None:
                continue
            if not isinstance(path, (str, Path)) or not str(path).strip():
                raise ValueError(f'[{tag}] G2P model path must be a nonempty path, got {path!r}')
            normalized_models[tag] = Path(path)

        object.__setattr__(self, 'engines', normalized_engines)
        object.__setattr__(self, 'voices', normalized_voices)
        object.__setattr__(self, 'mfa_models', normalized_models)

    def engine_for(self, lang):
        return self.engines.get(lang, self.default_engine)

    def is_external(self, lang):
        return self.engine_for(lang) in EXTERNAL_ENGINES

    def voice_for(self, lang):
        return self.voices.get(lang)

    def for_tags(self, tags):
        selected = set(tags)
        return G2PConfig(
            default_engine=self.default_engine,
            engines={k: v for k, v in self.engines.items() if k in selected},
            voices={k: v for k, v in self.voices.items() if k in selected},
            mfa_models={k: v for k, v in self.mfa_models.items() if k in selected},
        )

    def validate_for_tags(self, tags, *, allowed_tags=None):
        known = set(tags) | set(allowed_tags or ())
        unknown_engines = sorted(self.engines.keys() - known)
        if unknown_engines:
            raise ValueError('G2P engine supplied for unknown tag: ' + ', '.join(unknown_engines))
        unknown_voices = sorted(self.voices.keys() - known)
        if unknown_voices:
            raise ValueError('G2P voice supplied for unknown tag: ' + ', '.join(unknown_voices))
        unknown_models = sorted(self.mfa_models.keys() - known)
        if unknown_models:
            raise ValueError('G2P supplied for unknown tag: ' + ', '.join(unknown_models))
        for tag, voice in self.voices.items():
            if not self.is_external(tag):
                raise ValueError(
                    f'[{tag}] G2P voice {voice!r} cannot be used with engine {self.engine_for(tag)!r}'
                )
        for tag, path in self.mfa_models.items():
            if self.is_external(tag):
                raise ValueError(
                    f'[{tag}] MFA G2P model {path} cannot be combined with external G2P engine {self.engine_for(tag)!r}'
                )


def build_g2p_config(g2p_engine=None, g2p_engines=None, g2p_voices=None, g2p_models=None):
    """Normalize Python/CLI G2P engine, voice, and MFA model options into a G2PConfig."""
    if isinstance(g2p_engine, G2PConfig):
        if g2p_engines is None and g2p_voices is None and g2p_models is None:
            return g2p_engine
        if g2p_engines is not None and not isinstance(g2p_engines, Mapping):
            raise ValueError('g2p_engines must be a mapping from language tag to engine name')
        if g2p_voices is not None and not isinstance(g2p_voices, Mapping):
            raise ValueError('g2p_voices must be a mapping from language tag to voice name')
        if g2p_models is not None and not isinstance(g2p_models, Mapping):
            raise ValueError('g2p_models must be a mapping from language tag to model path')
        return G2PConfig(
            default_engine=g2p_engine.default_engine,
            engines={**g2p_engine.engines, **(g2p_engines or {})},
            voices={**g2p_engine.voices, **(g2p_voices or {})},
            mfa_models={**g2p_engine.mfa_models, **(g2p_models or {})},
        )
    if isinstance(g2p_engine, Mapping):
        if g2p_engines is not None:
            raise ValueError('pass either a mapping for g2p_engine or g2p_engines, not both')
        default_engine = DEFAULT_ENGINE
        engines = g2p_engine
    elif g2p_engine is None:
        default_engine = DEFAULT_ENGINE
        engines = {} if g2p_engines is None else g2p_engines
    else:
        default_engine = g2p_engine
        engines = {} if g2p_engines is None else g2p_engines
    return G2PConfig(
        default_engine=default_engine,
        engines=engines,
        voices={} if g2p_voices is None else g2p_voices,
        mfa_models={} if g2p_models is None else g2p_models,
    )


def parse_tag_paths(bindings):
    paths = {}
    for binding in bindings:
        lang, separator, path = binding.partition('=')
        if not separator or not re.fullmatch(LANG, lang) or not path:
            raise ValueError(f'expected LANG=PATH, got {binding!r}')
        if lang in paths:
            raise ValueError(f'duplicate binding for {lang}')
        paths[lang] = Path(path)
    return paths


def parse_g2p_engines(specs):
    """Parse --g2p-engine flags accepting NAME (global), TAG=NAME (per tag), or comma-separated lists."""
    default_engine = None
    overrides = {}
    for raw_spec in specs:
        for item in raw_spec.split(','):
            spec = item.strip()
            if not spec:
                if ',' in raw_spec:
                    raise ValueError(f'empty G2P engine item in {raw_spec!r}')
                raise ValueError(
                    f'unsupported G2P engine {spec!r}; expected one of: {", ".join(VALID_ENGINES)}'
                )
            if '=' in spec:
                tag, _, engine = spec.partition('=')
                tag = tag.strip()
                engine = engine.strip()
                if not re.fullmatch(LANG, tag) or not engine:
                    raise ValueError(f'expected ENGINE or LANG=ENGINE, got {spec!r}')
                if engine not in VALID_ENGINES:
                    raise ValueError(
                        f'[{tag}] unsupported G2P engine {engine!r}; expected one of: {", ".join(VALID_ENGINES)}'
                    )
                if tag in overrides:
                    raise ValueError(f'duplicate G2P engine binding for {tag}')
                overrides[tag] = engine
            else:
                if spec not in VALID_ENGINES:
                    raise ValueError(
                        f'unsupported G2P engine {spec!r}; expected one of: {", ".join(VALID_ENGINES)}'
                    )
                if default_engine is not None:
                    raise ValueError('duplicate default G2P engine')
                default_engine = spec
    return default_engine or DEFAULT_ENGINE, overrides


def parse_g2p_voices(specs):
    """Parse repeatable --g2p-voice TAG=VOICE flags."""
    voices = {}
    for spec in specs:
        tag, separator, voice = spec.partition('=')
        voice = voice.strip()
        if not separator or not re.fullmatch(LANG, tag) or not voice:
            raise ValueError(f'expected LANG=VOICE, got {spec!r}')
        if tag in voices:
            raise ValueError(f'duplicate G2P voice binding for {tag}')
        voices[tag] = voice
    return voices


def load_adapter(engine):
    """Load the adapter module providing predict_span for an external G2P engine."""
    if engine not in ENGINE_MODULES:
        raise ValueError(
            f'unsupported external G2P engine {engine!r}; expected one of: {", ".join(EXTERNAL_ENGINES)}'
        )
    module_name = ENGINE_MODULES[engine]
    full_name = f'{__package__}.{module_name}' if __package__ else module_name
    try:
        module = importlib.import_module(full_name)
    except ModuleNotFoundError as exc:
        extra = ENGINE_EXTRAS[engine]
        if exc.name in (full_name, module_name):
            raise ImportError(
                f'G2P engine {engine!r} adapter is not available '
                f'({full_name}; install extras with `kaldi-rust[{extra}]`)'
            ) from exc
        raise ImportError(
            f'G2P engine {engine!r} requires optional dependency {exc.name!r}; '
            f'install with `uv pip install "kaldi-rust[{extra}]"` or `pip install "kaldi-rust[{extra}]"`'
        ) from exc
    if not callable(getattr(module, 'predict_span', None)):
        raise ValueError(f'G2P adapter module {full_name!r} must define predict_span')
    return module


def predict_span_phones(engine, lang, ordered_words, *, voice=None):
    """Run an external engine's predict_span and validate the ordered phone tuples."""
    words = list(ordered_words)
    if not words:
        return []
    adapter = load_adapter(engine)
    try:
        predictions = adapter.predict_span(lang, words, voice=voice)
    except ModuleNotFoundError as exc:
        extra = ENGINE_EXTRAS.get(engine)
        hint = f'; install with `kaldi-rust[{extra}]`' if extra else ''
        raise ImportError(
            f'[{lang}] G2P engine {engine!r} requires missing dependency {exc.name!r}{hint}'
        ) from exc
    except ImportError:
        raise
    except (ValueError, RuntimeError) as exc:
        message = str(exc)
        prefix = []
        if f'[{lang}]' not in message:
            prefix.append(f'[{lang}]')
        if engine not in message:
            prefix.append(f'({engine})')
        if prefix:
            raise type(exc)(f'{" ".join(prefix)} {message}') from exc
        raise

    if isinstance(predictions, (str, bytes)) or not isinstance(predictions, (list, tuple)):
        raise ValueError(
            f'[{lang}] G2P engine {engine!r} returned {type(predictions).__name__}; '
            f'expected an ordered list of nonempty phone tuples'
        )
    if len(predictions) != len(words):
        raise ValueError(
            f'[{lang}] G2P engine {engine!r} returned {len(predictions)} pronunciation(s) '
            f'for {len(words)} word(s) in span {words!r}'
        )
    normalized = []
    for word, raw_phones in zip(words, predictions):
        if isinstance(raw_phones, (str, bytes)) or not isinstance(raw_phones, (tuple, list)):
            raise ValueError(
                f'[{lang}] G2P engine {engine!r} returned invalid pronunciation {raw_phones!r} '
                f'for word {word!r}; expected a nonempty tuple of phones'
            )
        phones = tuple(raw_phones)
        if not phones or not all(isinstance(p, str) and p and p.split() == [p] for p in phones):
            raise ValueError(
                f'[{lang}] G2P engine {engine!r} produced empty or invalid phones {phones!r} for word {word!r}'
            )
        normalized.append(phones)
    return normalized


def predict_span_variants(engine, lang, ordered_words, *, voice=None):
    """Return one or more ordered pronunciation choices per word for decoding."""
    words = list(ordered_words)
    predictions = predict_span_phones(engine, lang, words, voice=voice)
    if engine == 'g2p_en_variants' and words:
        return load_adapter(engine).homograph_variants(words, predictions)
    return [(phones,) for phones in predictions]


def contiguous_external_spans(words, config):
    """Yield (lang, start, end, ordered_words) for maximal contiguous external-G2P runs."""
    i = 0
    total = len(words)
    while i < total:
        token = words[i]
        lang = token['lang']
        if 'pronunciations' in token or not config.is_external(lang):
            i += 1
            continue
        start = i
        ordered = []
        while i < total and words[i]['lang'] == lang and 'pronunciations' not in words[i]:
            ordered.append(words[i]['word'])
            i += 1
        yield lang, start, i, ordered


def generate_mfa_oovs(lang, words, *, models, overrides=None):
    """Predict one complete pronunciation for each missing word in this tag using MFA G2P."""
    from montreal_forced_aligner.g2p.generator import PyniniGenerator, clean_up_word
    from montreal_forced_aligner.models import G2PModel
    from pynini.lib import rewrite

    override = (overrides or {}).get(lang)
    path = Path(override) if override is not None else None
    if path is None:
        acoustic_id = Path(models[lang]).stem
        model_id = DICTIONARY_IDS.get(acoustic_id, acoustic_id)
        pretrained = G2PModel.get_pretrained_path(model_id)
        if pretrained is None:
            raise ValueError(f'[{lang}] {words[0]!r} needs a pronunciation. Install a matching G2P '
                             f'with mfa model download g2p {model_id} if available, use '
                             f'--g2p {lang}=PATH, or supply pronunciations in the transcript.')
        path = Path(pretrained)
    if not path.exists():
        raise ValueError(f'[{lang}] G2P model not found: {path}')
    entries = {}
    with tempfile.TemporaryDirectory() as directory:
        model = G2PModel(path, root_directory=Path(directory))
        generator = PyniniGenerator(g2p_model=model, num_pronunciations=1)
        generator.setup()
        for word in words:
            cleaned, unknown = clean_up_word(word, model.meta['graphemes'],
                                             unicode_decomposition=model.meta['unicode_decomposition'])
            if unknown or not cleaned:
                raise ValueError(f'[{lang}] G2P {path.name} cannot cover {word!r}; '
                                 'supply a dictionary entry or explicit pronunciations')
            try:
                predictions = generator.rewriter(cleaned)
            except rewrite.Error:
                predictions = []
            if not predictions or not predictions[0].pronunciation.split():
                raise ValueError(f'[{lang}] G2P {path.name} produced no pronunciation for {word!r}; '
                                 'supply a dictionary entry or explicit pronunciations')
            entries[word] = {tuple(predictions[0].pronunciation.split()): 1.0}
    print(f'[{lang}] {path.name}: generated pronunciations for {len(entries)} distinct OOV(s)', file=sys.stderr)
    return entries
