"""Korean G2P engine backed by ``g2pk2`` for the ``korean_mfa`` phone inventory.

Exposes :func:`predict` returning ``{word: {phones: 1.0}}`` where each phone
belongs to the MFA Korean acoustic model inventory (excluding silence/special
tokens).

Optional dependency
-------------------
``g2pk2`` is optional and imported lazily on first non-empty prediction batch.
Install it in a ``uv`` or ``pip`` environment with::

    uv pip install g2pk2

If ``g2pk2`` (or one of its required runtime dependencies) is missing,
:func:`predict` raises :class:`ImportError` with installation guidance. If
``g2pk2.G2p()`` fails to initialize at runtime (for example, due to missing
MeCab/NLTK data), :func:`predict` raises :class:`RuntimeError` with the
underlying cause attached.
"""

from __future__ import annotations

from collections.abc import Iterable
import unicodedata
from typing import Any

DEFAULT_VOICE = "ko"

# Speech phones from the MFA Korean acoustic model (excluding <eps>, sil, spn).
KOREAN_MFA_PHONES: frozenset[str] = frozenset(
    {
        "b",
        "b\u02b2",
        "b\u02b7",
        "c",
        "c\u02b0",
        "c\u02b0\u02d0",
        "c\u0348",
        "d",
        "d\u0291",
        "d\u0291\u02b7",
        "d\u02b2",
        "d\u02b7",
        "e",
        "e\u02d0",
        "h",
        "i",
        "i\u02d0",
        "j",
        "k",
        "k\u02b0",
        "k\u02b0\u02d0",
        "k\u02b7",
        "k\u02b7\u02d0",
        "k\u031a",
        "k\u0348",
        "k\u0348\u02b7",
        "k\u0348\u02d0",
        "m",
        "m\u02b2",
        "m\u02b2\u02d0",
        "m\u02d0",
        "n",
        "n\u02d0",
        "o",
        "o\u02d0",
        "p",
        "p\u02b0",
        "p\u02b0\u02d0",
        "p\u02b2",
        "p\u02b2\u02d0",
        "p\u02b7",
        "p\u031a",
        "p\u0348",
        "p\u0348\u02b2",
        "p\u0348\u02b7",
        "p\u0348\u02d0",
        "s",
        "s\u02b0",
        "s\u02b0\u02d0",
        "s\u02b7",
        "s\u02d0",
        "s\u0348",
        "s\u0348\u02b7",
        "s\u0348\u02d0",
        "t",
        "t\u0255",
        "t\u0255\u02b0",
        "t\u0255\u02b0\u02d0",
        "t\u0255\u02b7",
        "t\u0255\u02b7\u02d0",
        "t\u0255\u02d0",
        "t\u0255\u0348",
        "t\u0255\u0348\u02b7",
        "t\u0255\u0348\u02d0",
        "t\u02b0",
        "t\u02b0\u02d0",
        "t\u02b2",
        "t\u02b7",
        "t\u02b7\u02d0",
        "t\u031a",
        "t\u0348",
        "t\u0348\u02b2",
        "t\u0348\u02d0",
        "u",
        "u\u02d0",
        "w",
        "x",
        "\u00e7",
        "\u014b",
        "\u0250",
        "\u0255\u02b0",
        "\u0255\u0348",
        "\u025b",
        "\u025b\u02d0",
        "\u025f",
        "\u0261",
        "\u0261\u02b7",
        "\u0263",
        "\u0265",
        "\u0266",
        "\u0268",
        "\u0268\u02d0",
        "\u026d",
        "\u026d\u02d0",
        "\u0270",
        "\u0272",
        "\u0278",
        "\u0278\u02b7",
        "\u027e",
        "\u027e\u02b2",
        "\u027e\u02b7",
        "\u028c",
        "\u028c\u02d0",
        "\u028e",
        "\u028e\u02d0",
        "\u029d",
        "\u03b2",
        "\u03b2\u02b7",
    }
)

_SUPPORTED_DEFAULT_TAGS: frozenset[str] = frozenset(
    {
        "ko",
        "kor",
        "ko-kr",
        "ko-hang",
        "ko-hang-kr",
        "kor-hang",
        "korean",
        "korean-mfa",
    }
)

_SUPPORTED_VOICES: frozenset[str] = _SUPPORTED_DEFAULT_TAGS | {"g2pk2"}

_HANGUL_BASE = 0xAC00
_HANGUL_END = 0xD7A3

_CHOSEONG: tuple[str, ...] = (
    "ㄱ",
    "ㄲ",
    "ㄴ",
    "ㄷ",
    "ㄸ",
    "ㄹ",
    "ㅁ",
    "ㅂ",
    "ㅃ",
    "ㅅ",
    "ㅆ",
    "ㅇ",
    "ㅈ",
    "ㅉ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
)

_JUNGSEONG: tuple[str, ...] = (
    "ㅏ",
    "ㅐ",
    "ㅑ",
    "ㅒ",
    "ㅓ",
    "ㅔ",
    "ㅕ",
    "ㅖ",
    "ㅗ",
    "ㅘ",
    "ㅙ",
    "ㅚ",
    "ㅛ",
    "ㅜ",
    "ㅝ",
    "ㅞ",
    "ㅟ",
    "ㅠ",
    "ㅡ",
    "ㅢ",
    "ㅣ",
)

_JONGSEONG: tuple[str, ...] = (
    "",
    "ㄱ",
    "ㄲ",
    "ㄳ",
    "ㄴ",
    "ㄵ",
    "ㄶ",
    "ㄷ",
    "ㄹ",
    "ㄺ",
    "ㄻ",
    "ㄼ",
    "ㄽ",
    "ㄾ",
    "ㄿ",
    "ㅀ",
    "ㅁ",
    "ㅂ",
    "ㅄ",
    "ㅅ",
    "ㅆ",
    "ㅇ",
    "ㅈ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
)

_VOWEL_PHONES: dict[str, tuple[str, ...]] = {
    "ㅏ": ("\u0250",),
    "ㅐ": ("\u025b",),
    "ㅑ": ("j", "\u0250"),
    "ㅒ": ("j", "\u025b"),
    "ㅓ": ("\u028c",),
    "ㅔ": ("e",),
    "ㅕ": ("j", "\u028c"),
    "ㅖ": ("j", "e"),
    "ㅗ": ("o",),
    "ㅘ": ("w", "\u0250"),
    "ㅙ": ("w", "\u025b"),
    "ㅚ": ("w", "e"),
    "ㅛ": ("j", "o"),
    "ㅜ": ("u",),
    "ㅝ": ("w", "\u028c"),
    "ㅞ": ("w", "e"),
    "ㅟ": ("\u0265", "i"),
    "ㅠ": ("j", "u"),
    "ㅡ": ("\u0268",),
    "ㅢ": ("\u0270", "i"),
    "ㅣ": ("i",),
}

_PALATAL_VOWELS: frozenset[str] = frozenset({"ㅣ", "ㅑ", "ㅒ", "ㅕ", "ㅖ", "ㅛ", "ㅠ", "ㅟ"})
_H_PALATAL_VOWELS: frozenset[str] = frozenset({"ㅣ", "ㅑ", "ㅒ", "ㅕ", "ㅖ", "ㅛ", "ㅠ"})

_CODA_PHONE: dict[str, str] = {
    "ㄱ": "k\u031a",
    "ㄲ": "k\u031a",
    "ㄳ": "k\u031a",
    "ㄺ": "k\u031a",
    "ㅋ": "k\u031a",
    "ㄴ": "n",
    "ㄵ": "n",
    "ㄶ": "n",
    "ㄷ": "t\u031a",
    "ㅅ": "t\u031a",
    "ㅆ": "t\u031a",
    "ㅈ": "t\u031a",
    "ㅊ": "t\u031a",
    "ㅌ": "t\u031a",
    "ㅎ": "t\u031a",
    "ㄹ": "\u026d",
    "ㄼ": "\u026d",
    "ㄽ": "\u026d",
    "ㄾ": "\u026d",
    "ㅀ": "\u026d",
    "ㅁ": "m",
    "ㄻ": "m",
    "ㅂ": "p\u031a",
    "ㅄ": "p\u031a",
    "ㄿ": "p\u031a",
    "ㅍ": "p\u031a",
    "ㅇ": "\u014b",
}

_OBSTRUENT_TO_NASAL_CODA: dict[str, str] = {
    "k\u031a": "ㅇ",
    "t\u031a": "ㄴ",
    "p\u031a": "ㅁ",
}

_COMPLEX_CODA_LIAISON: dict[str, tuple[str, str]] = {
    "ㄳ": ("ㄱ", "ㅆ"),
    "ㄵ": ("ㄴ", "ㅈ"),
    "ㄶ": ("", "ㄴ"),
    "ㄺ": ("ㄹ", "ㄱ"),
    "ㄻ": ("ㄹ", "ㅁ"),
    "ㄼ": ("ㄹ", "ㅂ"),
    "ㄽ": ("ㄹ", "ㅆ"),
    "ㄾ": ("ㄹ", "ㅌ"),
    "ㄿ": ("ㄹ", "ㅍ"),
    "ㅀ": ("", "ㄹ"),
    "ㅄ": ("ㅂ", "ㅆ"),
}

_VOICED_SONORANTS: frozenset[str] = frozenset(
    {
        "\u0250",
        "\u025b",
        "\u028c",
        "e",
        "o",
        "u",
        "\u0268",
        "i",
        "j",
        "w",
        "\u0265",
        "\u0270",
        "m",
        "n",
        "\u014b",
        "\u0272",
        "\u026d",
        "\u027e",
        "\u027e\u02b2",
        "\u028e",
    }
)

# Maps resolved voice -> (G2p factory object, lazily initialized G2p instance).
_G2P_CACHE: dict[str, tuple[Any, Any]] = {}


def _normalize_tag(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def resolve_voice(lang: str, voice: str | None = None) -> str:
    """Resolve a transcript language tag and optional voice to a Korean G2P voice."""
    if not isinstance(lang, str) or not lang.strip():
        raise ValueError(f"Invalid Korean G2P language tag {lang!r}: expected a non-empty string.")

    if voice is not None:
        if not isinstance(voice, str) or not voice.strip():
            raise ValueError(
                f"Unsupported Korean G2P voice {voice!r} for tag {lang!r}: "
                f"expected a non-empty Korean voice code."
            )
        normalized_voice = _normalize_tag(voice)
        if normalized_voice not in _SUPPORTED_VOICES:
            raise ValueError(
                f"Unsupported Korean G2P voice {voice!r} for tag {lang!r}; "
                f"supported Korean voice is {DEFAULT_VOICE!r} "
                f"(standard South Korean / korean_mfa)."
            )
        return DEFAULT_VOICE

    normalized_lang = _normalize_tag(lang)
    if normalized_lang in _SUPPORTED_DEFAULT_TAGS:
        return DEFAULT_VOICE

    raise ValueError(
        f"Unsupported language or dialect tag {lang!r} for Korean g2pk2 G2P; "
        f"supported defaults cover standard South Korean ('ko', 'ko-KR', 'kor', "
        f"'korean', 'korean_mfa'). Pass voice={DEFAULT_VOICE!r} explicitly for custom aliases."
    )


def _get_g2p(resolved_voice: str) -> Any:
    try:
        from g2pk2 import G2p
    except ImportError as exc:
        raise ImportError(
            "Korean G2P requires the optional 'g2pk2' package. "
            "Install it with `uv pip install g2pk2` (or `pip install g2pk2`)."
        ) from exc

    cached = _G2P_CACHE.get(resolved_voice)
    if cached is not None and cached[0] is G2p:
        return cached[1]

    try:
        instance = G2p()
    except ImportError as exc:
        raise ImportError(
            "Failed to initialize optional 'g2pk2' backend due to a missing dependency. "
            "Verify your installation with `uv pip install g2pk2`."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize g2pk2.G2p for voice {resolved_voice!r}: {exc}. "
            f"Ensure g2pk2 runtime resources (such as MeCab/NLTK data) are available."
        ) from exc

    _G2P_CACHE[resolved_voice] = (G2p, instance)
    return instance


def _decompose_hangul_syllable(ch: str) -> list[str] | None:
    code = ord(ch)
    if not (_HANGUL_BASE <= code <= _HANGUL_END):
        return None
    offset = code - _HANGUL_BASE
    onset_idx = offset // 588
    vowel_idx = (offset % 588) // 28
    coda_idx = offset % 28
    return [_CHOSEONG[onset_idx], _JUNGSEONG[vowel_idx], _JONGSEONG[coda_idx]]


def _apply_post_g2pk2_boundary_rules(syllables: list[list[str]]) -> None:
    """Apply residual phonetic liaison and nasalization across syllable boundaries.

    ``g2pk2`` performs orthographic phonology; this handles any remaining
    phonotactic coda+onset transitions in pronounced Hangul without repeating
    lexical or morphological grapheme rules.
    """
    for idx in range(len(syllables) - 1):
        left = syllables[idx]
        right = syllables[idx + 1]
        coda = left[2]
        if not coda:
            continue

        next_onset = right[0]
        next_vowel = right[1]

        # Post-g2pk2 liaison before null onset ㅇ.
        if next_onset == "ㅇ":
            if coda == "ㅇ":
                continue
            if coda == "ㅎ":
                left[2] = ""
                continue
            if coda in _COMPLEX_CODA_LIAISON:
                new_coda, new_onset = _COMPLEX_CODA_LIAISON[coda]
                if coda == "ㄾ" and next_vowel == "ㅣ":
                    new_onset = "ㅊ"
                left[2] = new_coda
                right[0] = new_onset
                continue
            if coda == "ㄷ" and next_vowel == "ㅣ":
                left[2] = ""
                right[0] = "ㅈ"
                continue
            if coda == "ㅌ" and next_vowel == "ㅣ":
                left[2] = ""
                right[0] = "ㅊ"
                continue
            left[2] = ""
            right[0] = coda
            continue

        coda_phone = _CODA_PHONE[coda]

        # Post-g2pk2 obstruent nasalization before ㄴ/ㅁ.
        if next_onset in {"ㄴ", "ㅁ"}:
            nasal_coda = _OBSTRUENT_TO_NASAL_CODA.get(coda_phone)
            if nasal_coda is not None:
                left[2] = nasal_coda
            continue

        # Post-g2pk2 nasalization of ㄹ after obstruent stops or non-coronal nasals.
        if next_onset == "ㄹ":
            nasal_coda = _OBSTRUENT_TO_NASAL_CODA.get(coda_phone)
            if nasal_coda is not None:
                left[2] = nasal_coda
                right[0] = "ㄴ"
            elif coda_phone in {"m", "\u014b"}:
                right[0] = "ㄴ"


def _onset_to_phone(
    onset: str,
    vowel: str,
    *,
    voiced: bool,
    prev_is_lateral_coda: bool,
) -> str | None:
    palatal = vowel in _PALATAL_VOWELS

    if onset == "ㅇ":
        return None
    if onset == "ㄱ":
        return "\u0261" if voiced else "k"
    if onset == "ㄲ":
        return "k\u0348"
    if onset == "ㅋ":
        return "k\u02b0"
    if onset == "ㄷ":
        return "d" if voiced else "t"
    if onset == "ㄸ":
        return "t\u0348"
    if onset == "ㅌ":
        return "t\u02b0"
    if onset == "ㅂ":
        return "b" if voiced else "p"
    if onset == "ㅃ":
        return "p\u0348"
    if onset == "ㅍ":
        return "p\u02b0"
    if onset == "ㅈ":
        return "d\u0291" if voiced else "t\u0255"
    if onset == "ㅉ":
        return "t\u0255\u0348"
    if onset == "ㅊ":
        return "t\u0255\u02b0"
    if onset == "ㅅ":
        return "\u0255\u02b0" if palatal else "s\u02b0"
    if onset == "ㅆ":
        return "\u0255\u0348" if palatal else "s\u0348"
    if onset == "ㄴ":
        return "\u0272" if palatal else "n"
    if onset == "ㅁ":
        return "m"
    if onset == "ㅎ":
        if vowel in _H_PALATAL_VOWELS:
            return "\u00e7"
        return "\u0266" if voiced else "h"
    if onset == "ㄹ":
        if prev_is_lateral_coda:
            return "\u028e" if palatal else "\u026d"
        return "\u027e\u02b2" if palatal else "\u027e"
    raise AssertionError(f"Unexpected Hangul onset jamo: {onset!r}")


def _convert_syllable_run_with_owners(
    syllables: list[list[str]],
    owners: list[int],
    *,
    words: list[str],
    lang: str,
    voice: str,
) -> list[tuple[str, ...]]:
    _apply_post_g2pk2_boundary_rules(syllables)

    grouped_phones: list[list[str]] = [[] for _ in words]
    last_phone: str | None = None
    for idx, (onset, vowel, coda) in enumerate(syllables):
        voiced = last_phone is not None and last_phone in _VOICED_SONORANTS
        prev_is_lateral_coda = (
            idx > 0
            and bool(syllables[idx - 1][2])
            and _CODA_PHONE[syllables[idx - 1][2]] == "\u026d"
        )

        syllable_phones: list[str] = []
        onset_phone = _onset_to_phone(
            onset,
            vowel,
            voiced=voiced,
            prev_is_lateral_coda=prev_is_lateral_coda,
        )
        if onset_phone is not None:
            syllable_phones.append(onset_phone)

        syllable_phones.extend(_VOWEL_PHONES[vowel])

        if coda:
            coda_phone = _CODA_PHONE[coda]
            if (
                coda_phone == "\u026d"
                and idx + 1 < len(syllables)
                and syllables[idx + 1][0] == "ㄹ"
                and syllables[idx + 1][1] in _PALATAL_VOWELS
            ):
                coda_phone = "\u028e"
            syllable_phones.append(coda_phone)

        owner_idx = owners[idx]
        owner_word = words[owner_idx]
        for phone in syllable_phones:
            if phone not in KOREAN_MFA_PHONES:
                raise ValueError(
                    f"Generated phone {phone!r} is not in the Korean MFA phone inventory "
                    f"for word {owner_word!r} (tag={lang!r}, voice={voice!r})."
                )
        grouped_phones[owner_idx].extend(syllable_phones)
        if syllable_phones:
            last_phone = syllable_phones[-1]

    return [tuple(phones) for phones in grouped_phones]


def _convert_syllable_run(
    syllables: list[list[str]],
    *,
    lang: str,
    word: str,
    voice: str,
) -> list[str]:
    if not syllables:
        return []
    (phones,) = _convert_syllable_run_with_owners(
        syllables,
        [0] * len(syllables),
        words=[word],
        lang=lang,
        voice=voice,
    )
    return list(phones)


def hangul_to_phones(
    text: str,
    *,
    lang: str = DEFAULT_VOICE,
    word: str | None = None,
    voice: str = DEFAULT_VOICE,
) -> tuple[str, ...]:
    """Convert pronounced Hangul text into MFA Korean acoustic model phones."""
    target_word = text if word is None else word
    normalized = unicodedata.normalize("NFC", text)

    runs: list[list[list[str]]] = []
    current_run: list[list[str]] = []

    for ch in normalized:
        if ch == " ":
            if current_run:
                runs.append(current_run)
                current_run = []
            continue
        decomposed = _decompose_hangul_syllable(ch)
        if decomposed is None:
            raise ValueError(
                f"Unsupported symbol {ch!r} (U+{ord(ch):04X}) in Korean G2P output "
                f"{text!r} for word {target_word!r} (tag={lang!r}, voice={voice!r})."
            )
        current_run.append(decomposed)

    if current_run:
        runs.append(current_run)

    if not runs:
        raise ValueError(
            f"Korean G2P produced no convertible Hangul syllables for word "
            f"{target_word!r} (tag={lang!r}, voice={voice!r}, output={text!r})."
        )

    all_phones: list[str] = []
    for run in runs:
        all_phones.extend(
            _convert_syllable_run(run, lang=lang, word=target_word, voice=voice)
        )
    return tuple(all_phones)


def predict(
    lang: str,
    words: Iterable[str],
    voice: str | None = None,
) -> dict[str, dict[tuple[str, ...], float]]:
    """Predict ``korean_mfa`` pronunciations for a batch of Korean words.

    Args:
        lang: Transcript language tag (ISO tag, MFA model name, or custom alias).
        words: Iterable of Korean words to convert.
        voice: Optional explicit Korean voice override (required for custom aliases).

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

    g2p = _get_g2p(resolved_voice)
    results: dict[str, dict[tuple[str, ...], float]] = {}
    for word in unique_words:
        pronounced = g2p(word)
        if not isinstance(pronounced, str):
            raise ValueError(
                f"Unexpected Korean G2P output {pronounced!r} for word {word!r} "
                f"(tag={lang!r}, voice={resolved_voice!r}): expected str."
            )
        phones = hangul_to_phones(
            pronounced,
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


def _split_span_output(
    pronounced: str,
    *,
    words: list[str],
    span_text: str,
    lang: str,
    voice: str,
) -> list[str]:
    groups = pronounced.split(" ")
    if len(groups) != len(words):
        raise ValueError(
            f"Cannot align Korean G2P output {pronounced!r} ({len(groups)} tokens) "
            f"to span {words!r} ({len(words)} words, input={span_text!r}, "
            f"tag={lang!r}, voice={voice!r}): word boundaries do not match."
        )
    for word, group in zip(words, groups):
        if not group or any(ch.isspace() for ch in group):
            raise ValueError(
                f"Cannot align Korean G2P output {pronounced!r} to word {word!r} "
                f"in span {words!r} (input={span_text!r}, "
                f"tag={lang!r}, voice={voice!r}): empty or ambiguous word boundary."
            )
    return groups


def _hangul_span_to_phones(
    spoken_words: list[str],
    *,
    words: list[str],
    lang: str,
    voice: str,
) -> list[tuple[str, ...]]:
    syllables: list[list[str]] = []
    owners: list[int] = []

    for token_idx, (word, spoken_word) in enumerate(zip(words, spoken_words)):
        normalized = unicodedata.normalize("NFC", spoken_word)
        token_start = len(syllables)
        for ch in normalized:
            decomposed = _decompose_hangul_syllable(ch)
            if decomposed is None:
                raise ValueError(
                    f"Unsupported symbol {ch!r} (U+{ord(ch):04X}) in Korean G2P output "
                    f"{spoken_word!r} for word {word!r} (tag={lang!r}, voice={voice!r})."
                )
            syllables.append(decomposed)
            owners.append(token_idx)
        if len(syllables) == token_start:
            raise ValueError(
                f"Korean G2P produced no convertible Hangul syllables for word "
                f"{word!r} (tag={lang!r}, voice={voice!r}, output={spoken_word!r})."
            )

    grouped_phones = _convert_syllable_run_with_owners(
        syllables,
        owners,
        words=words,
        lang=lang,
        voice=voice,
    )
    for word, spoken_word, phones in zip(words, spoken_words, grouped_phones):
        if not phones:
            raise ValueError(
                f"Korean G2P produced no convertible Hangul syllables for word "
                f"{word!r} (tag={lang!r}, voice={voice!r}, output={spoken_word!r})."
            )
    return grouped_phones


def predict_span(
    lang: str,
    words: Iterable[str],
    voice: str | None = None,
) -> list[tuple[str, ...]]:
    """Predict ``korean_mfa`` pronunciations for one contiguous Korean span.

    Calls ``g2pk2.G2p`` once on the space-joined span and maps the resulting
    adjacent Hangul syllables in one continuous phonological run while
    preserving per-word phone ownership in input order.
    """
    resolved_voice = resolve_voice(lang, voice)
    word_list = _validate_span_words(words, lang=lang, voice=resolved_voice)
    if not word_list:
        return []

    span_text = " ".join(word_list)
    g2p = _get_g2p(resolved_voice)
    pronounced = g2p(span_text)
    if not isinstance(pronounced, str):
        raise ValueError(
            f"Unexpected Korean G2P output {pronounced!r} for span {word_list!r} "
            f"(input={span_text!r}, tag={lang!r}, voice={resolved_voice!r}): expected str."
        )

    spoken_words = _split_span_output(
        pronounced,
        words=word_list,
        span_text=span_text,
        lang=lang,
        voice=resolved_voice,
    )
    return _hangul_span_to_phones(
        spoken_words,
        words=word_list,
        lang=lang,
        voice=resolved_voice,
    )
