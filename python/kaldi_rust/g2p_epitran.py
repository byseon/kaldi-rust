"""Spanish (``spa-Latn``) G2P engine backed by ``epitran`` for ``spanish_mfa``.

Exposes :func:`predict` returning ``{word: {phones: 1.0}}`` where each phone
belongs to the MFA Spanish acoustic model inventory (excluding silence/special
tokens). Only the ``spa-Latn`` Epitran language-script code is supported;
unsupported languages, scripts, and dialects (such as ``spa-Latn-eu`` or
``spa-Cyrl``) raise :class:`ValueError`.

Optional dependency
-------------------
``epitran`` is optional and imported lazily on first non-empty prediction batch.
Install it in a ``uv`` or ``pip`` environment with::

    uv pip install epitran

If ``epitran`` (or one of its required dependencies) is missing,
:func:`predict` raises :class:`ImportError` with installation guidance. If
``epitran.Epitran("spa-Latn")`` fails to load data tables at runtime,
:func:`predict` raises :class:`RuntimeError` with the underlying cause attached.
"""

from __future__ import annotations

from collections.abc import Iterable
import unicodedata
from typing import Any

SUPPORTED_VOICE = "spa-Latn"

# Speech phones from the MFA Spanish acoustic model (excluding <eps>, sil, spn).
SPANISH_MFA_PHONES: frozenset[str] = frozenset(
    {
        "a",
        "a\u0303",
        "b",
        "c",
        "d\u032a",
        "e",
        "e\u0303",
        "f",
        "h",
        "i",
        "i\u0303",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "o\u0303",
        "p",
        "r",
        "s",
        "t\u0283",
        "t\u032a",
        "u",
        "u\u0303",
        "v",
        "w",
        "x",
        "z",
        "\u00e7",
        "\u00f0",
        "\u014b",
        "\u025f",
        "\u025f\u029d",
        "\u0261",
        "\u0263",
        "\u0271",
        "\u0272",
        "\u027e",
        "\u0283",
        "\u028e",
        "\u029d",
        "\u03b2",
        "\u03b8",
    }
)

_SUPPORTED_DEFAULT_TAGS: frozenset[str] = frozenset(
    {
        "es",
        "spa",
        "es-latn",
        "spa-latn",
        "spanish",
        "spanish-mfa",
        "spanish-latin-america-mfa",
        "es-419",
        "es-ar",
        "es-bo",
        "es-cl",
        "es-co",
        "es-cr",
        "es-cu",
        "es-do",
        "es-ec",
        "es-gt",
        "es-hn",
        "es-la",
        "es-mx",
        "es-ni",
        "es-pa",
        "es-pe",
        "es-pr",
        "es-py",
        "es-sv",
        "es-us",
        "es-uy",
        "es-ve",
    }
)

_CASTILIAN_TAGS: frozenset[str] = frozenset(
    {
        "es-es",
        "spanish-spain-mfa",
        "spa-latn-eu",
    }
)

# Longest-match IPA token map into SPANISH_MFA_PHONES.
# Preserves compound affricates (tʃ, ɟʝ) and diacritics (d̪, t̪, ã..ũ), while
# normalizing tie-bars, NFC nasal vowels, and Epitran's plain t/d/g outputs.
_SPANISH_TOKEN_MAP: dict[str, str] = {
    **{phone: phone for phone in SPANISH_MFA_PHONES},
    "t\u0361\u0283": "t\u0283",
    "t\u035c\u0283": "t\u0283",
    "\u02a7": "t\u0283",
    "\u025f\u0361\u029d": "\u025f\u029d",
    "\u025f\u035c\u029d": "\u025f\u029d",
    "\u00e3": "a\u0303",
    "\u1ebd": "e\u0303",
    "\u0129": "i\u0303",
    "\u00f5": "o\u0303",
    "\u0169": "u\u0303",
    "c\u0327": "\u00e7",
    "t": "t\u032a",
    "d": "d\u032a",
    "g": "\u0261",
    "\u03b2\u031e": "\u03b2",
    "\u00f0\u031e": "\u00f0",
    "\u0263\u031e": "\u0263",
    "i\u032f": "j",
    "u\u032f": "w",
}

_MAX_TOKEN_LEN: int = max(len(token) for token in _SPANISH_TOKEN_MAP)
_IGNORED_IPA_MARKS: frozenset[str] = frozenset({"\u02c8", "\u02cc"})
_TIE_BARS: frozenset[str] = frozenset({"\u0361", "\u035c"})

# Maps Epitran code -> (Epitran class object, lazily initialized instance).
_EPITRAN_CACHE: dict[str, tuple[Any, Any]] = {}


def _normalize_tag(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def resolve_voice(lang: str, voice: str | None = None) -> str:
    """Resolve a transcript tag and optional Epitran code to ``'spa-Latn'``."""
    if not isinstance(lang, str) or not lang.strip():
        raise ValueError(f"Invalid Epitran language tag {lang!r}: expected a non-empty string.")

    if voice is not None:
        if not isinstance(voice, str) or not voice.strip():
            raise ValueError(
                f"Unsupported Epitran language-script code {voice!r} for tag {lang!r}; "
                f"only {SUPPORTED_VOICE!r} is supported."
            )
        if voice.strip().lower() == SUPPORTED_VOICE.lower():
            return SUPPORTED_VOICE
        raise ValueError(
            f"Unsupported Epitran language-script code {voice!r} for tag {lang!r}; "
            f"only {SUPPORTED_VOICE!r} is supported."
        )

    normalized_lang = _normalize_tag(lang)
    if normalized_lang in _SUPPORTED_DEFAULT_TAGS:
        return SUPPORTED_VOICE

    if normalized_lang in _CASTILIAN_TAGS:
        raise ValueError(
            f"Unsupported Spanish dialect tag {lang!r} for Epitran G2P: "
            f"Castilian/European Spanish ('spa-Latn-eu') is not supported; "
            f"only {SUPPORTED_VOICE!r} is supported "
            f"(pass voice={SUPPORTED_VOICE!r} explicitly to override)."
        )

    raise ValueError(
        f"Unsupported language, dialect, or script tag {lang!r} for Epitran G2P: "
        f"only Spanish ({SUPPORTED_VOICE!r}) is supported. "
        f"Pass voice={SUPPORTED_VOICE!r} explicitly for custom aliases."
    )


def _get_epitran(code: str) -> Any:
    try:
        import epitran
    except ImportError as exc:
        raise ImportError(
            "Spanish Epitran G2P requires the optional 'epitran' package. "
            "Install it with `uv pip install epitran` (or `pip install epitran`)."
        ) from exc

    epitran_cls = epitran.Epitran
    cached = _EPITRAN_CACHE.get(code)
    if cached is not None and cached[0] is epitran_cls:
        return cached[1]

    try:
        instance = epitran_cls(code)
    except ImportError as exc:
        raise ImportError(
            "Failed to initialize optional 'epitran' backend due to a missing dependency. "
            "Verify your installation with `uv pip install epitran`."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize epitran.Epitran({code!r}): {exc}. "
            f"Ensure epitran data tables for {code!r} are installed."
        ) from exc

    _EPITRAN_CACHE[code] = (epitran_cls, instance)
    return instance


def _is_combining_mark(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M")


def _extract_offending_cluster(ipa: str, start: int, min_end: int) -> str:
    end = min_end
    while end < len(ipa):
        ch = ipa[end]
        if ch in _TIE_BARS:
            end += 1
            if end < len(ipa):
                end += 1
            continue
        if _is_combining_mark(ch):
            end += 1
            continue
        break
    return ipa[start:end]


def _format_codepoints(symbol: str) -> str:
    return " ".join(f"U+{ord(ch):04X}" for ch in symbol)


def ipa_to_phones(
    ipa: str,
    *,
    lang: str = "es",
    word: str | None = None,
    voice: str = SUPPORTED_VOICE,
) -> tuple[str, ...]:
    """Tokenize Epitran Spanish IPA into ``spanish_mfa`` phones via longest-match."""
    target_word = ipa if word is None else word
    phones: list[str] = []

    i = 0
    n = len(ipa)
    while i < n:
        ch = ipa[i]
        if ch == " " or ch in _IGNORED_IPA_MARKS:
            i += 1
            continue

        matched_token: str | None = None
        for length in range(min(_MAX_TOKEN_LEN, n - i), 0, -1):
            candidate = ipa[i : i + length]
            if candidate in _SPANISH_TOKEN_MAP:
                matched_token = candidate
                break

        if matched_token is None:
            offending = _extract_offending_cluster(ipa, i, i + 1)
            raise ValueError(
                f"Unsupported symbol {offending!r} ({_format_codepoints(offending)}) "
                f"in Epitran IPA output {ipa!r} for word {target_word!r} "
                f"(tag={lang!r}, voice={voice!r})."
            )

        end = i + len(matched_token)
        if end < n and _is_combining_mark(ipa[end]):
            offending = _extract_offending_cluster(ipa, i, end)
            raise ValueError(
                f"Unsupported symbol {offending!r} ({_format_codepoints(offending)}) "
                f"in Epitran IPA output {ipa!r} for word {target_word!r} "
                f"(tag={lang!r}, voice={voice!r})."
            )

        phone = _SPANISH_TOKEN_MAP[matched_token]
        if phone not in SPANISH_MFA_PHONES:
            raise ValueError(
                f"Generated phone {phone!r} is not in the Spanish MFA phone inventory "
                f"for word {target_word!r} (tag={lang!r}, voice={voice!r})."
            )
        phones.append(phone)
        i = end

    if not phones:
        raise ValueError(
            f"Epitran produced no Spanish MFA phones for word {target_word!r} "
            f"(tag={lang!r}, voice={voice!r}, ipa={ipa!r})."
        )
    return tuple(phones)


def _transliterate_word(
    epi: Any,
    word: str,
    *,
    lang: str,
    voice: str,
) -> str:
    # Prefer transliterate() over trans_list(): Epitran's trans_list() relies on
    # panphon.ipa_segs(), which silently drops unrecognized symbols instead of
    # surfacing them.
    transliterate = getattr(epi, "transliterate", None)
    if callable(transliterate):
        ipa = transliterate(word)
        if not isinstance(ipa, str):
            raise ValueError(
                f"Unexpected Epitran transliterate output {ipa!r} for word {word!r} "
                f"(tag={lang!r}, voice={voice!r}): expected str."
            )
        return ipa

    trans_list = getattr(epi, "trans_list", None)
    if callable(trans_list):
        segments = trans_list(word)
        if not isinstance(segments, list) or not all(
            isinstance(seg, str) for seg in segments
        ):
            raise ValueError(
                f"Unexpected Epitran trans_list output {segments!r} for word {word!r} "
                f"(tag={lang!r}, voice={voice!r}): expected list[str]."
            )
        return "".join(segments)

    raise RuntimeError(
        f"Epitran backend {epi!r} does not expose 'transliterate' or 'trans_list' "
        f"(tag={lang!r}, voice={voice!r})."
    )


def predict(
    lang: str,
    words: Iterable[str],
    voice: str | None = None,
) -> dict[str, dict[tuple[str, ...], float]]:
    """Predict ``spanish_mfa`` pronunciations using Epitran ``spa-Latn``.

    Args:
        lang: Transcript language tag (Spanish ISO/dialect/MFA name, or custom alias).
        words: Iterable of Spanish words to convert.
        voice: Optional explicit Epitran code (only ``'spa-Latn'`` is supported).

    Returns:
        Mapping ``{word: {tuple_of_phones: 1.0}}``.
    """
    resolved_voice = resolve_voice(lang, voice)
    word_list = list(words)
    if not word_list:
        return {}

    unique_words: list[str] = []
    seen: set[str] = set()
    for word in word_list:
        if not isinstance(word, str) or not word.strip():
            raise ValueError(
                f"Invalid word {word!r} for tag {lang!r} (voice={resolved_voice!r}): "
                f"expected a non-empty string."
            )
        if word not in seen:
            seen.add(word)
            unique_words.append(word)

    epi = _get_epitran(resolved_voice)
    results: dict[str, dict[tuple[str, ...], float]] = {}
    for word in unique_words:
        ipa = _transliterate_word(epi, word, lang=lang, voice=resolved_voice)
        phones = ipa_to_phones(
            ipa,
            lang=lang,
            word=word,
            voice=resolved_voice,
        )
        results[word] = {phones: 1.0}
    return results


def _validate_span_words(
    words: Iterable[str],
    *,
    lang: str,
    voice: str,
) -> list[str]:
    word_list = list(words)
    for word in word_list:
        if not isinstance(word, str) or not word.strip():
            raise ValueError(
                f"Invalid word {word!r} in span {word_list!r} for tag {lang!r} "
                f"(voice={voice!r}): expected a non-empty string."
            )
        if any(ch.isspace() for ch in word):
            raise ValueError(
                f"Invalid word {word!r} in span {word_list!r} for tag {lang!r} "
                f"(voice={voice!r}): span words must not contain whitespace."
            )
    return word_list


def _transliterate_span(
    epi: Any,
    span_text: str,
    *,
    words: list[str],
    lang: str,
    voice: str,
) -> str:
    # Span prediction requires transliterate(), which preserves space separators
    # between words; trans_list() strips separators via panphon.ipa_segs().
    transliterate = getattr(epi, "transliterate", None)
    if not callable(transliterate):
        raise RuntimeError(
            f"Epitran backend {epi!r} does not expose 'transliterate' required to "
            f"preserve word separators for span {words!r} "
            f"(input={span_text!r}, tag={lang!r}, voice={voice!r})."
        )
    ipa = transliterate(span_text)
    if not isinstance(ipa, str):
        raise ValueError(
            f"Unexpected Epitran transliterate output {ipa!r} for span {words!r} "
            f"(input={span_text!r}, tag={lang!r}, voice={voice!r}): expected str."
        )
    return ipa


def _split_span_ipa(
    ipa: str,
    *,
    words: list[str],
    span_text: str,
    lang: str,
    voice: str,
) -> list[str]:
    groups = ipa.split(" ")
    if len(groups) != len(words):
        raise ValueError(
            f"Cannot align Epitran IPA output {ipa!r} ({len(groups)} groups) "
            f"to span {words!r} ({len(words)} words, input={span_text!r}, "
            f"tag={lang!r}, voice={voice!r}): word boundaries do not match."
        )
    for word, group in zip(words, groups):
        if not group or any(ch.isspace() for ch in group):
            raise ValueError(
                f"Cannot align Epitran IPA output {ipa!r} to word {word!r} "
                f"in span {words!r} (input={span_text!r}, "
                f"tag={lang!r}, voice={voice!r}): empty or ambiguous word boundary."
            )
    return groups


def predict_span(
    lang: str,
    words: Iterable[str],
    voice: str | None = None,
) -> list[tuple[str, ...]]:
    """Predict ``spanish_mfa`` pronunciations for one contiguous Spanish span.

    Calls ``epitran.Epitran.transliterate`` once on the space-joined span to
    preserve word separators and context, then maps each IPA group through
    :func:`ipa_to_phones` in input order.
    """
    resolved_voice = resolve_voice(lang, voice)
    word_list = _validate_span_words(words, lang=lang, voice=resolved_voice)
    if not word_list:
        return []

    span_text = " ".join(word_list)
    epi = _get_epitran(resolved_voice)
    ipa = _transliterate_span(
        epi,
        span_text,
        words=word_list,
        lang=lang,
        voice=resolved_voice,
    )
    ipa_groups = _split_span_ipa(
        ipa,
        words=word_list,
        span_text=span_text,
        lang=lang,
        voice=resolved_voice,
    )
    return [
        ipa_to_phones(
            ipa_group,
            lang=lang,
            word=word,
            voice=resolved_voice,
        )
        for word, ipa_group in zip(word_list, ipa_groups)
    ]
