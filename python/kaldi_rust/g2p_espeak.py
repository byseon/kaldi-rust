"""eSpeak NG G2P adapter for French, Spanish, and Korean MFA phone inventories.

Uses ``phonemizer.backend.EspeakBackend`` backed by the bundled ``espeakng-loader``
shared library and data directory (with fallback to a system eSpeak NG install if
``espeakng-loader`` is absent).

Public entry points:
    - ``predict(lang, words, voice=None) -> dict[str, dict[tuple[str, ...], float]]``
    - ``predict_span(lang, words, voice=None) -> list[tuple[str, ...]]``

Default eSpeak NG voices:
    - French (``fr``): ``"fr-fr"`` (also supports ``"fr-be"``, ``"fr-ch"``)
    - Spanish (``es``): ``"es"`` (also supports ``"es-419"`` / alias ``"es-la"``)
    - Korean (``ko``): ``"ko"``
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import threading
from typing import Any
import unicodedata

__all__ = [
    "DEFAULT_VOICES",
    "MODEL_PHONES",
    "SUPPORTED_FAMILIES",
    "VoiceSpec",
    "clear_backend_cache",
    "map_espeak_pronunciation",
    "predict",
    "predict_span",
    "resolve_voice",
]

SUPPORTED_FAMILIES: frozenset[str] = frozenset({"fr", "es", "ko"})

DEFAULT_VOICES: dict[str, str] = {
    "fr": "fr-fr",
    "es": "es",
    "ko": "ko",
}

# Exact MFA speech phone inventories (excluding non-speech tokens <eps>, sil, spn).
MODEL_PHONES: dict[str, frozenset[str]] = {
    "fr": frozenset(
        {
            "a",
            "b",
            "c",
            "d",
            "d\u0292",  # dʒ
            "e",
            "f",
            "i",
            "j",
            "k",
            "l",
            "m",
            "m\u02b2",  # mʲ
            "n",
            "o",
            "p",
            "s",
            "t",
            "ts",
            "t\u0283",  # tʃ
            "u",
            "v",
            "w",
            "y",
            "z",
            "\u00f8",  # ø
            "\u014b",  # ŋ
            "\u0153",  # œ
            "\u0251",  # ɑ
            "\u0251\u0303",  # ɑ̃
            "\u0254",  # ɔ
            "\u0254\u0303",  # ɔ̃
            "\u0259",  # ə
            "\u025b",  # ɛ
            "\u025b\u0303",  # ɛ̃
            "\u025f",  # ɟ
            "\u0261",  # ɡ
            "\u0265",  # ɥ
            "\u0272",  # ɲ
            "\u0281",  # ʁ
            "\u0283",  # ʃ
            "\u028e",  # ʎ
            "\u0292",  # ʒ
        }
    ),
    "es": frozenset(
        {
            "a",
            "a\u0303",  # ã
            "b",
            "c",
            "d\u032a",  # d̪
            "e",
            "e\u0303",  # ẽ
            "f",
            "h",
            "i",
            "i\u0303",  # ĩ
            "j",
            "k",
            "l",
            "m",
            "n",
            "o",
            "o\u0303",  # õ
            "p",
            "r",
            "s",
            "t\u0283",  # tʃ
            "t\u032a",  # t̪
            "u",
            "u\u0303",  # ũ
            "v",
            "w",
            "x",
            "z",
            "\u00e7",  # ç
            "\u00f0",  # ð
            "\u014b",  # ŋ
            "\u025f",  # ɟ
            "\u025f\u029d",  # ɟʝ
            "\u0261",  # ɡ
            "\u0263",  # ɣ
            "\u0271",  # ɱ
            "\u0272",  # ɲ
            "\u027e",  # ɾ
            "\u0283",  # ʃ
            "\u028e",  # ʎ
            "\u029d",  # ʝ
            "\u03b2",  # β
            "\u03b8",  # θ
        }
    ),
    "ko": frozenset(
        {
            "b",
            "b\u02b2",  # bʲ
            "b\u02b7",  # bʷ
            "c",
            "c\u02b0",  # cʰ
            "c\u02b0\u02d0",  # cʰː
            "c\u0348",  # c͈
            "d",
            "d\u0291",  # dʑ
            "d\u0291\u02b7",  # dʑʷ
            "d\u02b2",  # dʲ
            "d\u02b7",  # dʷ
            "e",
            "e\u02d0",  # eː
            "h",
            "i",
            "i\u02d0",  # iː
            "j",
            "k",
            "k\u02b0",  # kʰ
            "k\u02b0\u02d0",  # kʰː
            "k\u02b7",  # kʷ
            "k\u02b7\u02d0",  # kʷː
            "k\u031a",  # k̚
            "k\u0348",  # k͈
            "k\u0348\u02b7",  # k͈ʷ
            "k\u0348\u02d0",  # k͈ː
            "m",
            "m\u02b2",  # mʲ
            "m\u02b2\u02d0",  # mʲː
            "m\u02d0",  # mː
            "n",
            "n\u02d0",  # nː
            "o",
            "o\u02d0",  # oː
            "p",
            "p\u02b0",  # pʰ
            "p\u02b0\u02d0",  # pʰː
            "p\u02b2",  # pʲ
            "p\u02b2\u02d0",  # pʲː
            "p\u02b7",  # pʷ
            "p\u031a",  # p̚
            "p\u0348",  # p͈
            "p\u0348\u02b2",  # p͈ʲ
            "p\u0348\u02b7",  # p͈ʷ
            "p\u0348\u02d0",  # p͈ː
            "s",
            "s\u02b0",  # sʰ
            "s\u02b0\u02d0",  # sʰː
            "s\u02b7",  # sʷ
            "s\u02d0",  # sː
            "s\u0348",  # s͈
            "s\u0348\u02b7",  # s͈ʷ
            "s\u0348\u02d0",  # s͈ː
            "t",
            "t\u0255",  # tɕ
            "t\u0255\u02b0",  # tɕʰ
            "t\u0255\u02b0\u02d0",  # tɕʰː
            "t\u0255\u02b7",  # tɕʷ
            "t\u0255\u02b7\u02d0",  # tɕʷː
            "t\u0255\u02d0",  # tɕː
            "t\u0255\u0348",  # tɕ͈
            "t\u0255\u0348\u02b7",  # tɕ͈ʷ
            "t\u0255\u0348\u02d0",  # tɕ͈ː
            "t\u02b0",  # tʰ
            "t\u02b0\u02d0",  # tʰː
            "t\u02b2",  # tʲ
            "t\u02b7",  # tʷ
            "t\u02b7\u02d0",  # tʷː
            "t\u031a",  # t̚
            "t\u0348",  # t͈
            "t\u0348\u02b2",  # t͈ʲ
            "t\u0348\u02d0",  # t͈ː
            "u",
            "u\u02d0",  # uː
            "w",
            "x",
            "\u00e7",  # ç
            "\u014b",  # ŋ
            "\u0250",  # ɐ
            "\u0255\u02b0",  # ɕʰ
            "\u0255\u0348",  # ɕ͈
            "\u025b",  # ɛ
            "\u025b\u02d0",  # ɛː
            "\u025f",  # ɟ
            "\u0261",  # ɡ
            "\u0261\u02b7",  # ɡʷ
            "\u0263",  # ɣ
            "\u0265",  # ɥ
            "\u0266",  # ɦ
            "\u0268",  # ɨ
            "\u0268\u02d0",  # ɨː
            "\u026d",  # ɭ
            "\u026d\u02d0",  # ɭː
            "\u0270",  # ɰ
            "\u0272",  # ɲ
            "\u0278",  # ɸ
            "\u0278\u02b7",  # ɸʷ
            "\u027e",  # ɾ
            "\u027e\u02b2",  # ɾʲ
            "\u027e\u02b7",  # ɾʷ
            "\u028c",  # ʌ
            "\u028c\u02d0",  # ʌː
            "\u028e",  # ʎ
            "\u028e\u02d0",  # ʎː
            "\u029d",  # ʝ
            "\u03b2",  # β
            "\u03b2\u02b7",  # βʷ
        }
    ),
}


@dataclass(frozen=True)
class VoiceSpec:
    """Resolved target MFA model family and eSpeak NG voice candidates."""

    family: str
    voice: str
    candidates: tuple[str, ...]


_FR_FR = VoiceSpec("fr", "fr-fr", ("fr-fr", "fr"))
_FR_BE = VoiceSpec("fr", "fr-be", ("fr-be",))
_FR_CH = VoiceSpec("fr", "fr-ch", ("fr-ch",))
_ES_ES = VoiceSpec("es", "es", ("es", "es-es"))
_ES_419 = VoiceSpec("es", "es-419", ("es-419", "es-la"))
_KO = VoiceSpec("ko", "ko", ("ko", "ko-kr"))

# Standard ISO tags, dialect tags, and MFA model names -> default VoiceSpec.
_LANG_TAG_DEFAULTS: dict[str, VoiceSpec] = {
    # French
    "fr": _FR_FR,
    "fra": _FR_FR,
    "fre": _FR_FR,
    "french": _FR_FR,
    "fr-fr": _FR_FR,
    "fr-mfa": _FR_FR,
    "french-mfa": _FR_FR,
    "french-france": _FR_FR,
    "french-france-mfa": _FR_FR,
    "fr-be": _FR_BE,
    "french-be": _FR_BE,
    "french-belgium": _FR_BE,
    "french-belgium-mfa": _FR_BE,
    "fr-ch": _FR_CH,
    "french-ch": _FR_CH,
    "french-switzerland": _FR_CH,
    "french-switzerland-mfa": _FR_CH,
    # French dialects without a dedicated eSpeak NG voice fall back to fr-fr.
    "fr-ca": _FR_FR,
    "french-ca": _FR_FR,
    "french-canada": _FR_FR,
    "french-canada-mfa": _FR_FR,
    "fr-lu": _FR_FR,
    "fr-mc": _FR_FR,
    # Spanish (Spain / default)
    "es": _ES_ES,
    "spa": _ES_ES,
    "spanish": _ES_ES,
    "es-es": _ES_ES,
    "es-mfa": _ES_ES,
    "spanish-mfa": _ES_ES,
    "spanish-spain": _ES_ES,
    "spanish-spain-mfa": _ES_ES,
    "spanish-castilian": _ES_ES,
    "spanish-castilian-mfa": _ES_ES,
    # Spanish (Latin America)
    "es-419": _ES_419,
    "es-la": _ES_419,
    "es-latam": _ES_419,
    "spanish-la": _ES_419,
    "spanish-la-mfa": _ES_419,
    "spanish-latam": _ES_419,
    "spanish-latam-mfa": _ES_419,
    "spanish-latin-america": _ES_419,
    "spanish-latin-america-mfa": _ES_419,
    "es-ar": _ES_419,
    "es-bo": _ES_419,
    "es-cl": _ES_419,
    "es-co": _ES_419,
    "es-cr": _ES_419,
    "es-cu": _ES_419,
    "es-do": _ES_419,
    "es-ec": _ES_419,
    "es-gt": _ES_419,
    "es-hn": _ES_419,
    "es-mx": _ES_419,
    "es-ni": _ES_419,
    "es-pa": _ES_419,
    "es-pe": _ES_419,
    "es-pr": _ES_419,
    "es-py": _ES_419,
    "es-sv": _ES_419,
    "es-us": _ES_419,
    "es-uy": _ES_419,
    "es-ve": _ES_419,
    # Korean
    "ko": _KO,
    "kor": _KO,
    "korean": _KO,
    "ko-kr": _KO,
    "ko-kp": _KO,
    "ko-mfa": _KO,
    "korean-mfa": _KO,
    "korean-hangul": _KO,
    "korean-hangul-mfa": _KO,
    "korean-jamo-mfa": _KO,
}

# Explicit eSpeak NG voice codes and documented aliases.
_VOICE_ALIASES: dict[str, VoiceSpec] = {
    "fr": _FR_FR,
    "fr-fr": _FR_FR,
    "fr-be": _FR_BE,
    "fr-ch": _FR_CH,
    "es": _ES_ES,
    "es-es": _ES_ES,
    "es-419": _ES_419,
    "es-la": _ES_419,
    "ko": _KO,
    "ko-kr": _KO,
}

# Well-known unsupported ISO/MFA tags so mismatched lang/voice pairs (e.g. en + fr-fr)
# are rejected while arbitrary transcript aliases (e.g. l2, custom_tag) remain allowed.
_UNSUPPORTED_KNOWN_LANG_FAMILIES: dict[str, str] = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "en-us": "en",
    "en-gb": "en",
    "en-au": "en",
    "en-ca": "en",
    "en-mfa": "en",
    "english-mfa": "en",
    "english-us-mfa": "en",
    "english-uk-mfa": "en",
    "de": "de",
    "deu": "de",
    "ger": "de",
    "german": "de",
    "de-de": "de",
    "german-mfa": "de",
    "ja": "ja",
    "jpn": "ja",
    "japanese": "ja",
    "ja-jp": "ja",
    "japanese-mfa": "ja",
    "zh": "zh",
    "zho": "zh",
    "chi": "zh",
    "chinese": "zh",
    "mandarin": "zh",
    "zh-cn": "zh",
    "zh-tw": "zh",
    "mandarin-mfa": "zh",
    "it": "it",
    "ita": "it",
    "italian": "it",
    "it-it": "it",
    "pt": "pt",
    "por": "pt",
    "portuguese": "pt",
    "pt-br": "pt",
    "pt-pt": "pt",
    "ru": "ru",
    "rus": "ru",
    "russian": "ru",
    "ru-ru": "ru",
}

_LANG_SWITCH_RE = re.compile(r"\([A-Za-z0-9_+-]+\)")
_INTERIOR_TIE_RE = re.compile(r"(?<=.)[\u0361\u035c](?=.)")

# Post-base spacing/ASCII phonetic modifiers that belong to the preceding segment.
_POST_BASE_MODIFIERS: frozenset[str] = frozenset(
    {
        "'",  # ASCII ejective / Korean fortis marker
        "\u02b0",  # ʰ aspirated
        "\u02b2",  # ʲ palatalized
        "\u02b7",  # ʷ labialized
        "\u02bc",  # ʼ ejective / Korean fortis
        "\u02c0",  # ˀ glottalized
        "\u02d0",  # ː long
        "\u02d1",  # ˑ half-long
        "\u02de",  # ˞ rhotic hook
        "\u02ed",  # ˭ unaspirated / fortis
    }
)


def _normalize_tag(value: str) -> str:
    return value.strip().lower().replace("_", "-")


def _is_attached_modifier(ch: str) -> bool:
    return (
        ch in _POST_BASE_MODIFIERS
        or unicodedata.combining(ch) != 0
        or unicodedata.category(ch) == "Mn"
    )


def _build_french_phone_map() -> dict[str, tuple[str, ...]]:
    """Build French eSpeak NG IPA -> MFA phone mapping table."""
    # Start with all native French MFA model phones mapped to themselves.
    mapping: dict[str, tuple[str, ...]] = {p: (p,) for p in MODEL_PHONES["fr"]}

    # Documented French equivalents and approximations:
    mapping.update(
        {
            # ASCII 'g' normalized to IPA script 'ɡ'.
            "g": ("\u0261",),
            # Modern standard French /œ̃/ -> /ɛ̃/ merger (french_mfa omits œ̃),
            # plus alternate nasal vowel transcriptions.
            "\u0153\u0303": ("\u025b\u0303",),  # œ̃ -> ɛ̃
            "\u00f8\u0303": ("\u025b\u0303",),  # ø̃ -> ɛ̃
            "e\u0303": ("\u025b\u0303",),  # ẽ -> ɛ̃
            "\u1ebd": ("\u025b\u0303",),  # ẽ -> ɛ̃
            "\u00e6\u0303": ("\u025b\u0303",),  # æ̃ -> ɛ̃
            "a\u0303": ("\u0251\u0303",),  # ã -> ɑ̃
            "\u00e3": ("\u0251\u0303",),  # ã -> ɑ̃
            "o\u0303": ("\u0254\u0303",),  # õ -> ɔ̃
            "\u00f5": ("\u0254\u0303",),  # õ -> ɔ̃
            # Weak/caduc schwa emitted by eSpeak NG -> native ə.
            "\u1d4a": ("\u0259",),  # ᵊ -> ə
            # Dialectal / allophonic rhotics mapped to native uvular ʁ.
            "\u0280": ("\u0281",),  # ʀ -> ʁ
            "r": ("\u0281",),
            "\u027e": ("\u0281",),  # ɾ -> ʁ
            "\u0281\u031e": ("\u0281",),  # ʁ̞ -> ʁ
            "\u0281\u0325": ("\u0281",),  # ʁ̥ -> ʁ
            # Lateral, dental, syllabic, and devoiced sonorant allophones.
            "\u026b": ("l",),  # ɫ -> l
            "l\u032a": ("l",),  # l̪ -> l
            "l\u0329": ("l",),  # l̩ -> l
            "l\u0325": ("l",),  # l̥ -> l
            "t\u032a": ("t",),  # t̪ -> t
            "d\u032a": ("d",),  # d̪ -> d
            "n\u032a": ("n",),  # n̪ -> n
            "n\u0329": ("n",),  # n̩ -> n
            "n\u0325": ("n",),  # n̥ -> n
            "m\u0329": ("m",),  # m̩ -> m
            "m\u0325": ("m",),  # m̥ -> m
            "s\u032a": ("s",),  # s̪ -> s
            "z\u032a": ("z",),  # z̪ -> z
            "j\u0325": ("j",),  # j̥ -> j
            "w\u0325": ("w",),  # w̥ -> w
            "\u0265\u0325": ("\u0265",),  # ɥ̥ -> ɥ
            # Loanword aspirated stops collapsed to plain French stops.
            "p\u02b0": ("p",),  # pʰ -> p
            "t\u02b0": ("t",),  # tʰ -> t
            "k\u02b0": ("k",),  # kʰ -> k
            # Palatalized consonants mapped to native palatal model phones.
            "n\u02b2": ("\u0272",),  # nʲ -> ɲ
            "l\u02b2": ("\u028e",),  # lʲ -> ʎ
            "k\u02b2": ("c",),  # kʲ -> c
            "\u0261\u02b2": ("\u025f",),  # ɡʲ -> ɟ
            "g\u02b2": ("\u025f",),  # gʲ -> ɟ
            # Voiced alveolar affricate split into native d + z (fr has ts only).
            "dz": ("d", "z"),
            # Non-syllabic high vowels mapped to French glides.
            "i\u032f": ("j",),  # i̯ -> j
            "u\u032f": ("w",),  # u̯ -> w
            "y\u032f": ("\u0265",),  # y̯ -> ɥ
        }
    )

    # french_mfa has no contrastive length phones; collapse attached ː/ˑ on valid
    # French symbols (such as eSpeak's ɛː, oː, ɑ̃ː, œ̃ː) while rejecting orphan ː/ˑ.
    for symbol, phones in list(mapping.items()):
        mapping.setdefault(f"{symbol}\u02d0", phones)
        mapping.setdefault(f"{symbol}\u02d1", phones)

    return mapping


def _build_spanish_phone_map() -> dict[str, tuple[str, ...]]:
    """Build Spanish eSpeak NG IPA -> MFA phone mapping table."""
    # Start with all native Spanish MFA model phones mapped to themselves.
    mapping: dict[str, tuple[str, ...]] = {p: (p,) for p in MODEL_PHONES["es"]}

    # Documented Spanish equivalents and approximations:
    mapping.update(
        {
            # spanish_mfa encodes /t, d/ exclusively as dental t̪, d̪, while
            # eSpeak NG emits plain t, d (e.g. microplásticos -> ...|t|...).
            # Note: native "tʃ" (len 2) still wins over "t" via longest-match.
            "t": ("t\u032a",),  # t -> t̪
            "d": ("d\u032a",),  # d -> d̪
            "t\u02b0": ("t\u032a",),  # tʰ -> t̪
            "p\u02b0": ("p",),  # pʰ -> p
            "k\u02b0": ("k",),  # kʰ -> k
            # ASCII 'g' normalized to IPA script 'ɡ'.
            "g": ("\u0261",),
            # Precomposed NFC nasal vowels normalized to spanish_mfa decomposed form.
            "\u00e3": ("a\u0303",),  # ã -> ã
            "\u1ebd": ("e\u0303",),  # ẽ -> ẽ
            "\u0129": ("i\u0303",),  # ĩ -> ĩ
            "\u00f5": ("o\u0303",),  # õ -> õ
            "\u0169": ("u\u0303",),  # ũ -> ũ
            # Lowered approximant diacritic (U+031E) collapsed to native β, ð, ɣ, j, w.
            "\u03b2\u031e": ("\u03b2",),  # β̞ -> β
            "\u00f0\u031e": ("\u00f0",),  # ð̞ -> ð
            "\u0263\u031e": ("\u0263",),  # ɣ̞ -> ɣ
            "j\u031e": ("j",),  # j̞ -> j
            "w\u031e": ("w",),  # w̞ -> w
            # Non-syllabic high vowels mapped to Spanish glides.
            "i\u032f": ("j",),  # i̯ -> j
            "\u026a\u032f": ("j",),  # ɪ̯ -> j
            "u\u032f": ("w",),  # u̯ -> w
            "\u028a\u032f": ("w",),  # ʊ̯ -> w
            # Falling diphthongs emitted by eSpeak NG ph_spanish -> vowel + glide.
            "a\u026a": ("a", "j"),  # aɪ -> a j
            "e\u026a": ("e", "j"),  # eɪ -> e j
            "o\u026a": ("o", "j"),  # oɪ -> o j
            "u\u026a": ("u", "j"),  # uɪ -> u j
            "a\u028a": ("a", "w"),  # aʊ -> a w
            "e\u028a": ("e", "w"),  # eʊ -> e w
            "o\u028a": ("o", "w"),  # oʊ -> o w
            "i\u028a": ("i", "w"),  # iʊ -> i w
            # Phonetic vowel allophones collapsed to Spanish's 5-vowel system.
            "\u026a": ("i",),  # ɪ -> i
            "\u028a": ("u",),  # ʊ -> u
            "\u025b": ("e",),  # ɛ -> e
            "\u0254": ("o",),  # ɔ -> o
            "\u0250": ("a",),  # ɐ -> a
            "\u0251": ("a",),  # ɑ -> a
            # Dialectal fricative and affricate approximations.
            "\u03c7": ("x",),  # Castilian uvular χ -> velar x
            "d\u0292": ("\u025f\u029d",),  # dʒ -> native palatal affricate ɟʝ
            "\u0292": ("\u029d",),  # ʒ (zheísmo) -> native palatal ʝ
            "t\u0255": ("t\u0283",),  # tɕ -> native tʃ
            "ts": ("t\u032a", "s"),  # alveolar affricate -> dental t̪ + s
            "dz": ("d\u032a", "z"),  # voiced alveolar affricate -> dental d̪ + z
            # Dentalized, palatalized, syllabic, and rhotic consonant variants.
            "n\u032a": ("n",),  # n̪ -> n
            "n\u0329": ("n",),  # n̩ -> n
            "m\u0329": ("m",),  # m̩ -> m
            "n\u02b2": ("\u0272",),  # nʲ -> ɲ
            "l\u02b2": ("\u028e",),  # lʲ -> ʎ
            "l\u032a": ("l",),  # l̪ -> l
            "\u026b": ("l",),  # ɫ -> l
            "l\u0329": ("l",),  # l̩ -> l
            "s\u032a": ("s",),  # s̪ -> s
            "z\u032a": ("z",),  # z̪ -> z
            "\u0279": ("\u027e",),  # ɹ -> native tap ɾ
        }
    )

    # spanish_mfa has no contrastive length phones; collapse attached ː/ˑ (e.g. rː).
    for symbol, phones in list(mapping.items()):
        mapping.setdefault(f"{symbol}\u02d0", phones)
        mapping.setdefault(f"{symbol}\u02d1", phones)

    return mapping


def _build_korean_phone_map() -> dict[str, tuple[str, ...]]:
    """Build Korean eSpeak NG IPA -> MFA phone mapping table."""
    # Start with all 108 native Korean MFA model phones mapped to themselves.
    # This preserves native length (eː, ʌː, mː, ɭː, k͈ː, ...), aspiration,
    # fortis (͈), palatalization (ʲ), labialization (ʷ), and unreleased codas (̚).
    mapping: dict[str, tuple[str, ...]] = {p: (p,) for p in MODEL_PHONES["ko"]}

    # Documented Korean equivalents and approximations:
    mapping.update(
        {
            # ASCII 'g' normalized to IPA script 'ɡ'.
            "g": ("\u0261",),
            "g\u02b7": ("\u0261\u02b7",),  # gʷ -> ɡʷ
            "g\u02b2": ("\u025f",),  # gʲ -> ɟ
            "\u0261\u02b2": ("\u025f",),  # ɡʲ -> ɟ
            # eSpeak NG ph_korean emits ASCII 'h' for Korean aspirated stops and
            # affricates (ㅋ -> kh, ㅍ -> ph, ㅌ -> th, ㅊ -> tʃh) as single
            # pipe-delimited tokens; separate tokens (k|h, p|h) remain distinct.
            "kh": ("k\u02b0",),  # kh -> kʰ
            "kh\u02d0": ("k\u02b0\u02d0",),  # khː -> kʰː
            "kh\u02b2": ("c\u02b0",),  # khʲ -> cʰ
            "kh\u02b2\u02d0": ("c\u02b0\u02d0",),  # khʲː -> cʰː
            "kh\u02b7": ("k\u02b0", "w"),  # khʷ -> kʰ w
            "ph": ("p\u02b0",),  # ph -> pʰ
            "ph\u02d0": ("p\u02b0\u02d0",),  # phː -> pʰː
            "ph\u02b7": ("p\u02b0", "w"),  # phʷ -> pʰ w
            "th": ("t\u02b0",),  # th -> tʰ
            "th\u02d0": ("t\u02b0\u02d0",),  # thː -> tʰː
            "th\u02b7": ("t\u02b0", "w"),  # thʷ -> tʰ w
            "t\u0283h": ("t\u0255\u02b0",),  # tʃh -> tɕʰ
            "t\u0283h\u02d0": ("t\u0255\u02b0\u02d0",),  # tʃhː -> tɕʰː
            "t\u0283h\u02b7": ("t\u0255\u02b0", "w"),  # tʃhʷ -> tɕʰ w
            "t\u0255h": ("t\u0255\u02b0",),  # tɕh -> tɕʰ
            "t\u0255h\u02d0": ("t\u0255\u02b0\u02d0",),  # tɕhː -> tɕʰː
            "t\u0255h\u02b7": ("t\u0255\u02b0", "w"),  # tɕhʷ -> tɕʰ w
            # eSpeak NG ph_korean uses 'q' for unreleased velar coda ㄱ (e.g. 국물 -> ɡ|u|q|m|u|ɫ).
            "q": ("k\u031a",),  # q -> k̚
            "q\u031a": ("k\u031a",),  # q̚ -> k̚
            "\u0261\u031a": ("k\u031a",),  # ɡ̚ -> k̚
            "g\u031a": ("k\u031a",),  # g̚ -> k̚
            "d\u031a": ("t\u031a",),  # d̚ -> t̚
            "b\u031a": ("p\u031a",),  # b̚ -> p̚
            # eSpeak NG coda lateral 'ɫ' (and plain 'l') mapped to korean_mfa 'ɭ' / 'ɭː'.
            "\u026b": ("\u026d",),  # ɫ -> ɭ
            "\u026b\u02d0": ("\u026d\u02d0",),  # ɫː -> ɭː
            "l": ("\u026d",),  # l -> ɭ
            "l\u02d0": ("\u026d\u02d0",),  # lː -> ɭː
            "l\u032a": ("\u026d",),  # l̪ -> ɭ
            "l\u0329": ("\u026d",),  # l̩ -> ɭ
            "l\u02b2": ("\u028e",),  # lʲ -> ʎ
            "\u026b\u02b2": ("\u028e",),  # ɫʲ -> ʎ
            "\u026d\u02b2": ("\u028e",),  # ɭʲ -> ʎ
            "l\u02b2\u02d0": ("\u028e\u02d0",),  # lʲː -> ʎː
            "\u026b\u02b2\u02d0": ("\u028e\u02d0",),  # ɫʲː -> ʎː
            "\u026d\u02b2\u02d0": ("\u028e\u02d0",),  # ɭʲː -> ʎː
            # Non-tap rhotic symbols mapped to native Korean flap ɾ.
            "r": ("\u027e",),  # r -> ɾ
            "\u0279": ("\u027e",),  # ɹ -> ɾ
            "\u027d": ("\u027e",),  # ɽ -> ɾ
            # Vowel equivalents:
            # - Hangul ㅏ is encoded as ɐ in korean_mfa (no 'a'/'ɑ').
            # - Hangul ㅡ is often ɯ in eSpeak NG -> ɨ/ɨː in korean_mfa.
            # - Hangul ㅐ / ㅓ variants æ / ɔ / ə -> ɛ / ʌ (preserving length).
            # - Hangul ㅚ (ø/œ) and ㅟ (y) -> modern Korean diphthongs w+e / w+i.
            # - Hangul ㅢ diphthong token ɯi / ɯɪ -> native glide ɰ + i.
            "a": ("\u0250",),  # a -> ɐ
            "\u0251": ("\u0250",),  # ɑ -> ɐ
            "\u026f": ("\u0268",),  # ɯ -> ɨ
            "\u026f\u02d0": ("\u0268\u02d0",),  # ɯː -> ɨː
            "\u00e6": ("\u025b",),  # æ -> ɛ
            "\u00e6\u02d0": ("\u025b\u02d0",),  # æː -> ɛː
            "\u0254": ("\u028c",),  # ɔ -> ʌ
            "\u0254\u02d0": ("\u028c\u02d0",),  # ɔː -> ʌː
            "\u0259": ("\u028c",),  # ə -> ʌ
            "\u0259\u02d0": ("\u028c\u02d0",),  # əː -> ʌː
            "\u00f8": ("w", "e"),  # ø -> w e
            "\u00f8\u02d0": ("w", "e\u02d0"),  # øː -> w eː
            "\u0153": ("w", "e"),  # œ -> w e
            "\u0153\u02d0": ("w", "e\u02d0"),  # œː -> w eː
            "y": ("w", "i"),  # y -> w i
            "y\u02d0": ("w", "i\u02d0"),  # yː -> w iː
            "\u026fi": ("\u0270", "i"),  # ɯi -> ɰ i
            "\u026f\u026a": ("\u0270", "i"),  # ɯɪ -> ɰ i
            "\u026a": ("i",),  # ɪ -> i
            "\u028a": ("u",),  # ʊ -> u
            "i\u032f": ("j",),  # i̯ -> j
            "\u026a\u032f": ("j",),  # ɪ̯ -> j
            "u\u032f": ("w",),  # u̯ -> w
            "\u028a\u032f": ("w",),  # ʊ̯ -> w
            "o\u032f": ("w",),  # o̯ -> w
            "\u026f\u032f": ("\u0270",),  # ɯ̯ -> ɰ
            # Postalveolar affricates/fricatives mapped to Korean alveolo-palatal phones.
            "t\u0283": ("t\u0255",),  # tʃ -> tɕ
            "t\u0283\u02b0": ("t\u0255\u02b0",),  # tʃʰ -> tɕʰ
            "t\u0283\u02b0\u02d0": ("t\u0255\u02b0\u02d0",),  # tʃʰː -> tɕʰː
            "t\u0283\u02b7": ("t\u0255\u02b7",),  # tʃʷ -> tɕʷ
            "t\u0283\u02d0": ("t\u0255\u02d0",),  # tʃː -> tɕː
            "d\u0292": ("d\u0291",),  # dʒ -> dʑ
            "d\u0292\u02b7": ("d\u0291\u02b7",),  # dʒʷ -> dʑʷ
            "\u0255": ("\u0255\u02b0",),  # plain ɕ -> korean_mfa ɕʰ
            "\u0283": ("\u0255\u02b0",),  # ʃ -> ɕʰ
            "\u0283\u02b0": ("\u0255\u02b0",),  # ʃʰ -> ɕʰ
            "\u0291": ("d\u0291",),  # ʑ -> dʑ
            "\u0292": ("d\u0291",),  # ʒ -> dʑ
            # Fortis (͈) on non-native postalveolar/voiced bases.
            "t\u0283\u0348": ("t\u0255\u0348",),  # tʃ͈ -> tɕ͈
            "t\u0283\u0348\u02d0": ("t\u0255\u0348\u02d0",),  # tʃ͈ː -> tɕ͈ː
            "t\u0283\u0348\u02b7": ("t\u0255\u0348\u02b7",),  # tʃ͈ʷ -> tɕ͈ʷ
            "\u0283\u0348": ("\u0255\u0348",),  # ʃ͈ -> ɕ͈
            "\u0261\u0348": ("k\u0348",),  # ɡ͈ -> k͈
            "g\u0348": ("k\u0348",),  # g͈ -> k͈
            "d\u0348": ("t\u0348",),  # d͈ -> t͈
            "b\u0348": ("p\u0348",),  # b͈ -> p͈
            # Dental, palatal, syllabic, and labialized secondary articulations.
            "t\u032a": ("t",),  # t̪ -> t
            "d\u032a": ("d",),  # d̪ -> d
            "n\u032a": ("n",),  # n̪ -> n
            "s\u032a": ("s",),  # s̪ -> s
            "n\u0329": ("n",),  # n̩ -> n
            "m\u0329": ("m",),  # m̩ -> m
            "n\u02b2": ("\u0272",),  # nʲ -> ɲ
            "k\u02b2": ("c",),  # kʲ -> c
            "k\u02b0\u02b2": ("c\u02b0",),  # kʰʲ -> cʰ
            "k\u0348\u02b2": ("c\u0348",),  # k͈ʲ -> c͈
            "h\u02b2": ("\u00e7",),  # hʲ -> ç
            "s\u02b2": ("\u0255\u02b0",),  # sʲ -> ɕʰ
            "s\u0348\u02b2": ("\u0255\u0348",),  # s͈ʲ -> ɕ͈
            "h\u02b7": ("\u0278\u02b7",),  # hʷ -> ɸʷ
            "k\u02b0\u02b7": ("k\u02b0", "w"),  # kʰʷ -> kʰ w
            "t\u02b0\u02b7": ("t\u02b0", "w"),  # tʰʷ -> tʰ w
            "p\u02b0\u02b7": ("p\u02b0", "w"),  # pʰʷ -> pʰ w
            "t\u0255\u02b0\u02b7": ("t\u0255\u02b0", "w"),  # tɕʰʷ -> tɕʰ w
            "t\u0283\u02b0\u02b7": ("t\u0255\u02b0", "w"),  # tʃʰʷ -> tɕʰ w
            "m\u02b7": ("m", "w"),  # mʷ -> m w
            "n\u02b7": ("n", "w"),  # nʷ -> n w
        }
    )

    # eSpeak NG versions encode Korean fortis consonants (ㄲ, ㄸ, ㅃ, ㅆ, ㅉ) with
    # ͈ (native above), ʼ (U+02BC), ASCII ', ˀ (U+02C0), or ˭ (U+02ED).
    for marker in ("\u02bc", "'", "\u02c0", "\u02ed"):
        mapping.update(
            {
                f"k{marker}": ("k\u0348",),
                f"k{marker}\u02d0": ("k\u0348\u02d0",),
                f"k{marker}\u02b7": ("k\u0348\u02b7",),
                f"\u0261{marker}": ("k\u0348",),
                f"g{marker}": ("k\u0348",),
                f"t{marker}": ("t\u0348",),
                f"t{marker}\u02d0": ("t\u0348\u02d0",),
                f"t{marker}\u02b2": ("t\u0348\u02b2",),
                f"d{marker}": ("t\u0348",),
                f"p{marker}": ("p\u0348",),
                f"p{marker}\u02d0": ("p\u0348\u02d0",),
                f"p{marker}\u02b2": ("p\u0348\u02b2",),
                f"p{marker}\u02b7": ("p\u0348\u02b7",),
                f"b{marker}": ("p\u0348",),
                f"s{marker}": ("s\u0348",),
                f"s{marker}\u02d0": ("s\u0348\u02d0",),
                f"s{marker}\u02b7": ("s\u0348\u02b7",),
                f"t\u0255{marker}": ("t\u0255\u0348",),
                f"t\u0255{marker}\u02d0": ("t\u0255\u0348\u02d0",),
                f"t\u0255{marker}\u02b7": ("t\u0255\u0348\u02b7",),
                f"t\u0283{marker}": ("t\u0255\u0348",),
                f"t\u0283{marker}\u02d0": ("t\u0255\u0348\u02d0",),
                f"t\u0283{marker}\u02b7": ("t\u0255\u0348\u02b7",),
                f"d\u0291{marker}": ("t\u0255\u0348",),
                f"d\u0292{marker}": ("t\u0255\u0348",),
                f"\u0255{marker}": ("\u0255\u0348",),
                f"\u0283{marker}": ("\u0255\u0348",),
                f"c{marker}": ("c\u0348",),
            }
        )

    # Preserve every native and explicitly mapped ː phone above, and collapse
    # non-contrastive ː/ˑ only where korean_mfa has no long counterpart (e.g. ɐː).
    for symbol, phones in list(mapping.items()):
        if not symbol.endswith(("\u02d0", "\u02d1")):
            mapping.setdefault(f"{symbol}\u02d0", phones)
            mapping.setdefault(f"{symbol}\u02d1", phones)

    return mapping


_PHONE_MAPS: dict[str, dict[str, tuple[str, ...]]] = {
    "fr": _build_french_phone_map(),
    "es": _build_spanish_phone_map(),
    "ko": _build_korean_phone_map(),
}

_PHONE_MAP_MAX_LEN: dict[str, int] = {
    family: max(len(symbol) for symbol in phone_map)
    for family, phone_map in _PHONE_MAPS.items()
}


def _validate_phone_maps() -> None:
    for family, phone_map in _PHONE_MAPS.items():
        inventory = MODEL_PHONES[family]
        for symbol, mapped in phone_map.items():
            if not symbol:
                raise AssertionError(f"Empty source symbol in {family!r} phone map")
            if not mapped:
                raise AssertionError(f"Empty target phones for {symbol!r} in {family!r}")
            for phone in mapped:
                if phone not in inventory:
                    raise AssertionError(
                        f"Mapped phone {phone!r} for {symbol!r} is not in {family!r} inventory"
                    )


_validate_phone_maps()

# Runtime backend caching, serialized to avoid concurrent C-library access and
# never reconfiguring a backend's voice in place.
_ESPEAK_LOCK = threading.Lock()
_UNSET = object()
_ACTIVE_DATA_PATH_CACHE: dict[tuple[Any, str | None, str | None], str | None] = {}
_SUPPORTED_LANGUAGES_CACHE: dict[tuple[Any, str | None, str | None], dict[str, str]] = {}
_BACKEND_CACHE: dict[tuple[Any, str | None, str | None, str], Any] = {}


def clear_backend_cache() -> None:
    """Clear cached eSpeak NG backend instances and voice discovery tables."""
    with _ESPEAK_LOCK:
        _ACTIVE_DATA_PATH_CACHE.clear()
        _SUPPORTED_LANGUAGES_CACHE.clear()
        _BACKEND_CACHE.clear()


def resolve_voice(lang: str, voice: str | None = None) -> VoiceSpec:
    """Resolve transcript tag ``lang`` and optional explicit ``voice`` to a VoiceSpec.

    ``lang`` may be a standard ISO tag, dialect tag, MFA model name, or an arbitrary
    transcript alias when paired with a supported explicit ``voice``.
    """
    if not isinstance(lang, str) or not lang.strip():
        raise ValueError(f"Invalid language tag {lang!r}: must be a non-empty string")

    norm_lang = _normalize_tag(lang)
    lang_spec = _LANG_TAG_DEFAULTS.get(norm_lang)
    unsupported_known_family = _UNSUPPORTED_KNOWN_LANG_FAMILIES.get(norm_lang)

    if voice is None:
        if lang_spec is None:
            supported = ", ".join(sorted(SUPPORTED_FAMILIES))
            raise ValueError(
                f"Unsupported language tag {lang!r} for eSpeak NG (voice=None); "
                f"supported model families are {supported} "
                f"(or pass an explicit supported voice for an alias tag)"
            )
        return lang_spec

    if not isinstance(voice, str) or not voice.strip():
        raise ValueError(
            f"Invalid eSpeak NG voice {voice!r} for tag {lang!r}: "
            f"voice must be None or a non-empty string"
        )

    norm_voice = _normalize_tag(voice)
    voice_spec = _VOICE_ALIASES.get(norm_voice)
    if voice_spec is None:
        supported_voices = ", ".join(sorted(_VOICE_ALIASES))
        raise ValueError(
            f"Unsupported eSpeak NG voice {voice!r} for tag {lang!r}; "
            f"supported voices/aliases are: {supported_voices}"
        )

    if lang_spec is not None and lang_spec.family != voice_spec.family:
        raise ValueError(
            f"Unsupported lang/voice combination: tag {lang!r} implies model family "
            f"{lang_spec.family!r}, but voice {voice!r} belongs to family "
            f"{voice_spec.family!r}"
        )

    if unsupported_known_family is not None:
        raise ValueError(
            f"Unsupported lang/voice combination: tag {lang!r} implies unsupported "
            f"language family {unsupported_known_family!r}, incompatible with "
            f"voice {voice!r} (family {voice_spec.family!r})"
        )

    return voice_spec


def map_espeak_pronunciation(
    family: str,
    raw_pronunciation: str,
    *,
    lang: str,
    word: str,
    span: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Map raw eSpeak NG pipe-delimited IPA output to validated MFA model phones.

    Uses greedy longest-match segmentation per IPA chunk, strips prosodic stress
    marks (ˈ, ˌ) and interior tie bars (͡, ͜), preserves native model phones, and
    raises ``ValueError`` with tag, word, and offending symbol on any unknown symbol.
    """
    span_context = f", span {list(span)!r}" if span is not None else ""

    if family not in _PHONE_MAPS:
        raise ValueError(
            f"Unsupported model family {family!r} for tag {lang!r}, word {word!r}"
            f"{span_context}"
        )

    if not isinstance(raw_pronunciation, str) or not raw_pronunciation.strip():
        raise ValueError(
            f"eSpeak NG produced no phones for tag {lang!r}, word {word!r}"
            f"{span_context} (model={family!r})"
        )

    phone_map = _PHONE_MAPS[family]
    max_len = _PHONE_MAP_MAX_LEN[family]
    phones: list[str] = []

    for group in raw_pronunciation.split():
        for raw_token in group.split("|"):
            if not raw_token:
                continue

            switch_match = _LANG_SWITCH_RE.search(raw_token)
            if switch_match is not None:
                flag = switch_match.group(0)
                raise ValueError(
                    f"Unsupported eSpeak NG symbol {flag!r} (language switch) "
                    f"in token {raw_token!r} for tag {lang!r}, word {word!r}"
                    f"{span_context} (model={family!r}, raw={raw_pronunciation!r})"
                )

            # None of the FR/ES/KO MFA inventories encode prosodic stress marks.
            cleaned = raw_token.replace("\u02c8", "").replace("\u02cc", "")
            if not cleaned:
                continue

            # Remove tie bars only when joining two segments inside a token.
            cleaned = _INTERIOR_TIE_RE.sub("", cleaned)

            pos = 0
            length_cleaned = len(cleaned)
            while pos < length_cleaned:
                matched_phones: tuple[str, ...] | None = None
                matched_end = pos
                max_cand = min(max_len, length_cleaned - pos)

                for cand_len in range(max_cand, 0, -1):
                    end = pos + cand_len
                    # Never split a base segment away from a following combining
                    # diacritic or post-base phonetic modifier.
                    if end < length_cleaned and _is_attached_modifier(cleaned[end]):
                        continue
                    candidate = cleaned[pos:end]
                    mapped = phone_map.get(candidate)
                    if mapped is not None:
                        matched_phones = mapped
                        matched_end = end
                        break

                if matched_phones is None:
                    offending_end = pos + 1
                    while offending_end < length_cleaned and _is_attached_modifier(
                        cleaned[offending_end]
                    ):
                        offending_end += 1
                    offending = cleaned[pos:offending_end]
                    raise ValueError(
                        f"Unsupported eSpeak NG symbol {offending!r} in token "
                        f"{raw_token!r} for tag {lang!r}, word {word!r}"
                        f"{span_context} (model={family!r}, raw={raw_pronunciation!r})"
                    )

                phones.extend(matched_phones)
                pos = matched_end

    if not phones:
        raise ValueError(
            f"eSpeak NG produced no mappable phones for tag {lang!r}, word {word!r}"
            f"{span_context} (model={family!r}, raw={raw_pronunciation!r})"
        )

    valid_phones = MODEL_PHONES[family]
    for phone in phones:
        if phone not in valid_phones:
            raise ValueError(
                f"Mapped phone {phone!r} is not in {family!r} model inventory "
                f"for tag {lang!r}, word {word!r}{span_context}"
            )

    return tuple(phones)


_PHONE_SEPARATOR = "|"
_WORD_SEPARATOR = " "
_WRAPPER_DATA_ATTRS: tuple[str, ...] = (
    "data_path",
    "_ESPEAK_DATA_PATH",
    "_DATA_PATH",
    "_data_path",
)


def _load_espeak_dependencies() -> tuple[Any, Any, Any, str | None, str | None]:
    """Lazily import phonemizer and resolve bundled espeakng-loader paths."""
    try:
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        from phonemizer.separator import Separator
    except ImportError as exc:
        raise ImportError(
            "eSpeak NG G2P requires 'phonemizer' (and 'espeakng-loader' for "
            "the bundled eSpeak NG library and voice data)."
        ) from exc

    lib_path: str | None = None
    data_path: str | None = None
    try:
        import espeakng_loader
    except ImportError:
        espeakng_loader = None

    if espeakng_loader is not None:
        raw_lib = espeakng_loader.get_library_path()
        if raw_lib is not None:
            lib_text = str(raw_lib).strip()
            if lib_text:
                lib_path = lib_text
        raw_data = espeakng_loader.get_data_path()
        if raw_data is not None:
            data_text = str(raw_data).strip()
            if data_text:
                data_path = data_text

    return EspeakBackend, EspeakWrapper, Separator, lib_path, data_path


def _validate_espeak_wrapper(
    wrapper_cls: Any,
    lib_path: str | None,
    data_path: str | None,
) -> None:
    """Verify EspeakWrapper supports safe library and data-path configuration.

    Older ``phonemizer`` builds lack ``EspeakWrapper.set_data_path``; loading
    ``espeakng-loader``'s bundled library without configuring its data path
    causes eSpeak NG to miss ``phontab`` and can abort the host process.
    """
    if lib_path is not None and not callable(
        getattr(wrapper_cls, "set_library", None)
    ):
        raise RuntimeError(
            "Installed 'phonemizer' EspeakWrapper does not support "
            "set_library(...), which is required to load espeakng-loader."
        )
    if data_path is not None and not callable(
        getattr(wrapper_cls, "set_data_path", None)
    ):
        raise RuntimeError(
            "Installed 'phonemizer' EspeakWrapper does not support "
            "set_data_path(...); refusing to invoke bundled eSpeak NG without "
            "configuring its data path (missing phontab can abort the host "
            "process). Install a phonemizer wheel supporting "
            "EspeakWrapper.set_data_path (e.g. phonemizer-fork)."
        )
    if lib_path is not None and data_path is None:
        raise RuntimeError(
            "Bundled eSpeak NG library path was provided without a data path; "
            "refusing to invoke eSpeak NG without configuring phontab data."
        )


def _candidate_data_paths(data_path: str | None) -> tuple[str | None, ...]:
    """Return data path candidates (direct espeak-ng-data dir, then parent fallback)."""
    if data_path is None:
        return (None,)
    path_obj = Path(data_path)
    parent = str(path_obj.parent)
    if path_obj.name == "espeak-ng-data" and parent != data_path:
        return (data_path, parent)
    return (data_path,)


@contextmanager
def _espeak_runtime_env(
    wrapper_cls: Any,
    lib_path: str | None,
    data_path: str | None,
) -> Iterator[None]:
    """Scope EspeakWrapper and ESPEAK_DATA_PATH configuration without global leakage."""
    _validate_espeak_wrapper(wrapper_cls, lib_path, data_path)

    prev_env_data_path = os.environ.get("ESPEAK_DATA_PATH")
    has_prev_lib_attr = hasattr(wrapper_cls, "_ESPEAK_LIBRARY")
    prev_lib = (
        getattr(wrapper_cls, "_ESPEAK_LIBRARY", None) if has_prev_lib_attr else None
    )

    prev_data_attr: str | None = None
    prev_wrapper_data: Any = None
    existing_data_attrs: set[str] = set()
    if data_path is not None:
        for attr in _WRAPPER_DATA_ATTRS:
            if hasattr(wrapper_cls, attr):
                existing_data_attrs.add(attr)
                if prev_data_attr is None:
                    prev_data_attr = attr
                    prev_wrapper_data = getattr(wrapper_cls, attr)

    try:
        if lib_path is not None:
            wrapper_cls.set_library(lib_path)
        if data_path is not None:
            os.environ["ESPEAK_DATA_PATH"] = data_path
            wrapper_cls.set_data_path(str(data_path))
        yield
    finally:
        if data_path is not None:
            if prev_env_data_path is None:
                os.environ.pop("ESPEAK_DATA_PATH", None)
            else:
                os.environ["ESPEAK_DATA_PATH"] = prev_env_data_path
            try:
                wrapper_cls.set_data_path(prev_wrapper_data)
            except (TypeError, ValueError, OSError, RuntimeError):
                if prev_data_attr is not None:
                    setattr(wrapper_cls, prev_data_attr, prev_wrapper_data)
                else:
                    for attr in _WRAPPER_DATA_ATTRS:
                        if attr not in existing_data_attrs and hasattr(
                            wrapper_cls, attr
                        ):
                            setattr(wrapper_cls, attr, None)
        if lib_path is not None:
            try:
                wrapper_cls.set_library(prev_lib)
            except (TypeError, ValueError, OSError, RuntimeError):
                if has_prev_lib_attr:
                    wrapper_cls._ESPEAK_LIBRARY = prev_lib


def _phonemize_with_espeak(
    spec: VoiceSpec,
    query_texts: list[str],
    *,
    lang: str,
    voice: str | None,
    span: Sequence[str] | None = None,
) -> list[str]:
    """Run phonemizer EspeakBackend for ``query_texts`` under scoped configuration."""
    backend_cls, wrapper_cls, separator_cls, lib_path, data_path = (
        _load_espeak_dependencies()
    )
    _validate_espeak_wrapper(wrapper_cls, lib_path, data_path)
    separator = separator_cls(
        phone=_PHONE_SEPARATOR,
        word=_WORD_SEPARATOR,
        syllable=None,
    )
    span_context = f", span {list(span)!r}" if span is not None else ""

    with _ESPEAK_LOCK:
        env_key = (backend_cls, lib_path, data_path)
        active_data_path = _ACTIVE_DATA_PATH_CACHE.get(env_key, _UNSET)

        if active_data_path is _UNSET:
            candidates = _candidate_data_paths(data_path)
            last_exc: Exception | None = None
            supported_map: dict[str, str] | None = None
            chosen_data_path: str | None = None

            for idx, cand_data in enumerate(candidates):
                try:
                    with _espeak_runtime_env(wrapper_cls, lib_path, cand_data):
                        raw_supported = backend_cls.supported_languages()
                    if not raw_supported and idx + 1 < len(candidates):
                        continue
                    supported_map = {k.lower(): k for k in raw_supported}
                    chosen_data_path = cand_data
                    break
                except (RuntimeError, OSError) as exc:
                    last_exc = exc

            if supported_map is None:
                if last_exc is not None:
                    raise last_exc
                supported_map = {}

            active_data_path = chosen_data_path
            _ACTIVE_DATA_PATH_CACHE[env_key] = active_data_path
            _SUPPORTED_LANGUAGES_CACHE[(backend_cls, lib_path, active_data_path)] = (
                supported_map
            )
        else:
            supported_map = _SUPPORTED_LANGUAGES_CACHE[
                (backend_cls, lib_path, active_data_path)
            ]

        resolved_voice: str | None = None
        for candidate in spec.candidates:
            matched = supported_map.get(candidate.lower())
            if matched is not None:
                resolved_voice = matched
                break

        if resolved_voice is None:
            requested = voice if voice is not None else spec.voice
            raise ValueError(
                f"eSpeak NG voice {requested!r} (for tag {lang!r}{span_context}) "
                f"is not available in the installed eSpeak NG voices "
                f"(tried {spec.candidates!r})"
            )

        backend_key = (backend_cls, lib_path, active_data_path, resolved_voice)
        with _espeak_runtime_env(wrapper_cls, lib_path, active_data_path):
            backend = _BACKEND_CACHE.get(backend_key)
            if backend is None:
                backend = backend_cls(resolved_voice, with_stress=False)
                _BACKEND_CACHE[backend_key] = backend

            raw_outputs = backend.phonemize(
                query_texts,
                separator=separator,
                strip=True,
            )

    if isinstance(raw_outputs, str):
        raise RuntimeError(
            f"Expected sequence of pronunciations from eSpeak NG for tag {lang!r}"
            f"{span_context}, got str"
        )
    outputs = list(raw_outputs)
    if len(outputs) != len(query_texts):
        raise RuntimeError(
            f"Unexpected eSpeak NG output count for tag {lang!r}{span_context}: "
            f"expected {len(query_texts)}, got {len(outputs)}"
        )
    return outputs


def predict(
    lang: str,
    words: Iterable[str],
    voice: str | None = None,
) -> dict[str, dict[tuple[str, ...], float]]:
    """Predict MFA model phone sequences for ``words`` via eSpeak NG.

    Args:
        lang: Transcript language tag (ISO tag, dialect, MFA model name, or an
            arbitrary alias when ``voice`` is provided).
        words: Iterable of word strings to phonemize.
        voice: Optional explicit eSpeak NG voice or alias (e.g. ``"fr-fr"``,
            ``"fr-be"``, ``"es"``, ``"es-419"``, ``"es-la"``, ``"ko"``).

    Returns:
        Mapping ``{word: {tuple_of_nonempty_model_phones: 1.0}}``.
    """
    if isinstance(words, (str, bytes)):
        raise TypeError("words must be an iterable of word strings, not str or bytes")

    spec = resolve_voice(lang, voice)

    word_list = list(words)
    if not word_list:
        return {}

    unique_words: list[str] = []
    seen: set[str] = set()
    for word in word_list:
        if not isinstance(word, str):
            raise ValueError(
                f"Invalid word {word!r} for tag {lang!r}: word must be a string"
            )
        if not word.strip() or "\n" in word or "\r" in word:
            raise ValueError(
                f"Invalid word {word!r} for tag {lang!r}: word must be non-empty "
                f"and single-line"
            )
        if word not in seen:
            seen.add(word)
            unique_words.append(word)

    query_words = [word.strip() for word in unique_words]
    raw_outputs = _phonemize_with_espeak(
        spec,
        query_words,
        lang=lang,
        voice=voice,
    )

    predictions: dict[str, dict[tuple[str, ...], float]] = {}
    for word, raw_pron in zip(unique_words, raw_outputs):
        phones = map_espeak_pronunciation(
            spec.family,
            raw_pron,
            lang=lang,
            word=word,
        )
        predictions[word] = {phones: 1.0}

    return predictions


def _split_span_pronunciation(
    raw_span: Any,
    *,
    words: list[str],
    lang: str,
    family: str,
    word_separator: str = _WORD_SEPARATOR,
) -> list[str]:
    """Strictly split a span pronunciation into one validated group per word."""
    if not isinstance(raw_span, str) or not raw_span.strip():
        raise ValueError(
            f"eSpeak NG produced no pronunciation for tag {lang!r}, "
            f"span {words!r} (model={family!r}, raw={raw_span!r})"
        )

    if "\n" in raw_span or "\r" in raw_span:
        raise ValueError(
            f"eSpeak NG produced multi-line output for tag {lang!r}, "
            f"span {words!r} (model={family!r}, raw={raw_span!r})"
        )

    groups = raw_span.split(word_separator)
    if len(groups) != len(words):
        raise ValueError(
            f"eSpeak NG word group count mismatch for tag {lang!r}, "
            f"span {words!r} (model={family!r}): expected {len(words)} "
            f"groups, got {len(groups)} (raw={raw_span!r})"
        )

    for idx, (word, group) in enumerate(zip(words, groups)):
        if not group or any(ch.isspace() for ch in group):
            raise ValueError(
                f"eSpeak NG produced malformed word group {group!r} at index "
                f"{idx} for tag {lang!r}, word {word!r}, span {words!r} "
                f"(model={family!r}, raw={raw_span!r})"
            )

    return groups


_MAX_FULL_PREFIX_SPAN = 32
_MAX_ANCHORED_WINDOW = 16


def _has_mappable_phone_candidate(group: str) -> bool:
    """Return True if a raw eSpeak group has at least one non-stress phone token."""
    return any(
        token.strip("\u02c8\u02cc")
        for token in group.split(_PHONE_SEPARATOR)
        if token
    )


def _validate_ownership_probe(
    raw_probe: Any,
    *,
    probe_words: list[str],
    probe_kind: str,
    span: list[str],
    lang: str,
    family: str,
    word_separator: str = _WORD_SEPARATOR,
) -> list[str]:
    """Validate that an ownership probe produces one well-formed group per word."""
    try:
        groups = _split_span_pronunciation(
            raw_probe,
            words=probe_words,
            lang=lang,
            family=family,
            word_separator=word_separator,
        )
    except ValueError as exc:
        raise ValueError(
            f"eSpeak NG word group ownership check failed for tag {lang!r}, "
            f"span {span!r} (model={family!r}) on {probe_kind} {probe_words!r}: "
            f"{exc}"
        ) from exc

    for idx, (word, group) in enumerate(zip(probe_words, groups)):
        if not _has_mappable_phone_candidate(group):
            raise ValueError(
                f"eSpeak NG word group ownership check failed for tag {lang!r}, "
                f"span {span!r} (model={family!r}) on {probe_kind} {probe_words!r}: "
                f"word {word!r} at index {idx} has no mappable phones "
                f"(raw={raw_probe!r})"
            )

    return groups


def _validate_bounded_span_ownership(
    spec: VoiceSpec,
    *,
    word_list: list[str],
    query_words: list[str],
    lang: str,
    voice: str | None,
) -> list[str]:
    """Validate span group ownership in a single phonemize call (n <= limit)."""
    n = len(query_words)
    joined_sentence = " ".join(query_words)
    query_texts: list[str] = []
    seen_queries: set[str] = set()

    def _add_query(text: str) -> None:
        if text not in seen_queries:
            seen_queries.add(text)
            query_texts.append(text)

    _add_query(joined_sentence)
    for token in query_words:
        _add_query(token)

    probes: list[tuple[str, str, list[str]]] = []
    seen_words: set[str] = set()
    for orig_word, token in zip(word_list, query_words):
        if token not in seen_words:
            seen_words.add(token)
            probes.append((token, "word", [orig_word]))

    if n >= 3:
        for end in range(2, n):
            prefix_text = " ".join(query_words[:end])
            _add_query(prefix_text)
            probes.append((prefix_text, "prefix", word_list[:end]))
        for start in range(1, n - 1):
            suffix_text = " ".join(query_words[start:])
            _add_query(suffix_text)
            probes.append((suffix_text, "suffix", word_list[start:]))

    raw_outputs = _phonemize_with_espeak(
        spec,
        query_texts,
        lang=lang,
        voice=voice,
        span=word_list,
    )
    output_by_text = dict(zip(query_texts, raw_outputs))

    groups = _split_span_pronunciation(
        output_by_text[joined_sentence],
        words=word_list,
        lang=lang,
        family=spec.family,
        word_separator=_WORD_SEPARATOR,
    )

    if n == 1:
        return groups

    validated_texts: set[str] = set()
    for probe_text, probe_kind, probe_words in probes:
        if probe_text in validated_texts:
            continue
        _validate_ownership_probe(
            output_by_text[probe_text],
            probe_words=probe_words,
            probe_kind=probe_kind,
            span=word_list,
            lang=lang,
            family=spec.family,
            word_separator=_WORD_SEPARATOR,
        )
        validated_texts.add(probe_text)

    return groups


def _validate_long_span_ownership(
    spec: VoiceSpec,
    *,
    word_list: list[str],
    query_words: list[str],
    lang: str,
    voice: str | None,
) -> list[str]:
    """Validate span group ownership in bounded O(n) input size for long spans."""
    n = len(query_words)
    joined_sentence = " ".join(query_words)
    query_texts: list[str] = []
    seen_queries: set[str] = set()

    def _add_query(text: str) -> None:
        if text not in seen_queries:
            seen_queries.add(text)
            query_texts.append(text)

    _add_query(joined_sentence)
    for token in query_words:
        _add_query(token)
    for idx in range(n - 1):
        _add_query(f"{query_words[idx]} {query_words[idx + 1]}")

    raw_outputs = _phonemize_with_espeak(
        spec,
        query_texts,
        lang=lang,
        voice=voice,
        span=word_list,
    )
    output_by_text = dict(zip(query_texts, raw_outputs))

    groups = _split_span_pronunciation(
        output_by_text[joined_sentence],
        words=word_list,
        lang=lang,
        family=spec.family,
        word_separator=_WORD_SEPARATOR,
    )

    isolated_groups: dict[str, str] = {}
    for orig_word, token in zip(word_list, query_words):
        if token in isolated_groups:
            continue
        word_groups = _validate_ownership_probe(
            output_by_text[token],
            probe_words=[orig_word],
            probe_kind="word",
            span=word_list,
            lang=lang,
            family=spec.family,
            word_separator=_WORD_SEPARATOR,
        )
        isolated_groups[token] = word_groups[0]

    validated_pairs: dict[str, list[str]] = {}
    for idx in range(n - 1):
        pair_text = f"{query_words[idx]} {query_words[idx + 1]}"
        if pair_text in validated_pairs:
            continue
        validated_pairs[pair_text] = _validate_ownership_probe(
            output_by_text[pair_text],
            probe_words=word_list[idx : idx + 2],
            probe_kind="pair",
            span=word_list,
            lang=lang,
            family=spec.family,
            word_separator=_WORD_SEPARATOR,
        )

    changed_indices = [
        idx
        for idx, (group, token) in enumerate(zip(groups, query_words))
        if group != isolated_groups[token]
    ]
    if not changed_indices:
        return groups

    runs: list[tuple[int, int]] = []
    run_start = changed_indices[0]
    run_end = changed_indices[0]
    for idx in changed_indices[1:]:
        if idx == run_end + 1:
            run_end = idx
        else:
            runs.append((run_start, run_end))
            run_start = idx
            run_end = idx
    runs.append((run_start, run_end))

    merged_windows: list[tuple[int, int]] = []
    for r_start, r_end in runs:
        w_start = max(0, r_start - 1)
        w_end = min(n - 1, r_end + 1)
        while (
            w_start > 0
            and isolated_groups[query_words[w_start]]
            == isolated_groups[query_words[w_start - 1]]
        ):
            w_start -= 1
        while (
            w_end + 1 < n
            and isolated_groups[query_words[w_end]]
            == isolated_groups[query_words[w_end + 1]]
        ):
            w_end += 1
        while merged_windows and w_start <= merged_windows[-1][1]:
            prev_start, prev_end = merged_windows.pop()
            w_start = min(prev_start, w_start)
            w_end = max(prev_end, w_end)
        merged_windows.append((w_start, w_end))

    local_probes: list[tuple[str, str, list[str]]] = []
    local_query_texts: list[str] = []
    seen_local: set[tuple[str, int]] = set()
    seen_local_texts: set[str] = set()
    corroborations: list[tuple[int, tuple[str, int], int, list[str], int, int]] = []
    probe_groups: dict[tuple[str, int], list[str]] = {
        (joined_sentence, n): groups,
        **{(text, 2): grp for text, grp in validated_pairs.items()},
    }

    def _queue_probe(
        kind: str, sub_q: list[str], sub_orig: list[str]
    ) -> tuple[str, int]:
        text = " ".join(sub_q)
        key = (text, len(sub_orig))
        if key in probe_groups or key in seen_local:
            return key
        seen_local.add(key)
        local_probes.append((text, kind, sub_orig))
        if text not in output_by_text and text not in seen_local_texts:
            seen_local_texts.add(text)
            local_query_texts.append(text)
        return key

    for w_start, w_end in merged_windows:
        win_len = w_end - w_start + 1
        if win_len > _MAX_ANCHORED_WINDOW:
            for idx in range(w_start, w_end + 1):
                t_start = max(0, idx - 1)
                t_end = min(n - 1, idx + 1)
                sub_orig = word_list[t_start : t_end + 1]
                key = _queue_probe(
                    "window triplet",
                    query_words[t_start : t_end + 1],
                    sub_orig,
                )
                corroborations.append(
                    (idx, key, idx - t_start, sub_orig, w_start, w_end)
                )
            continue
        win_q = query_words[w_start : w_end + 1]
        win_orig = word_list[w_start : w_end + 1]
        _queue_probe("window", win_q, win_orig)
        for end in range(2, win_len):
            _queue_probe("window prefix", win_q[:end], win_orig[:end])
        for start in range(1, win_len - 1):
            _queue_probe("window suffix", win_q[start:], win_orig[start:])

    if local_query_texts:
        local_raw = _phonemize_with_espeak(
            spec,
            local_query_texts,
            lang=lang,
            voice=voice,
            span=word_list,
        )
        output_by_text.update(zip(local_query_texts, local_raw, strict=True))

    for text, kind, sub_orig in local_probes:
        probe_groups[(text, len(sub_orig))] = _validate_ownership_probe(
            output_by_text[text],
            probe_words=sub_orig,
            probe_kind=kind,
            span=word_list,
            lang=lang,
            family=spec.family,
            word_separator=_WORD_SEPARATOR,
        )

    for idx, key, center_offset, sub_orig, w_start, w_end in corroborations:
        local_group = probe_groups[key][center_offset]
        if local_group != groups[idx]:
            win_len = w_end - w_start + 1
            raise ValueError(
                f"eSpeak NG word group ownership could not be verified within "
                f"bounded validation for tag {lang!r}, span {word_list!r} "
                f"(model={spec.family!r}): context-changed window "
                f"{word_list[w_start : w_end + 1]!r} (length {win_len}, "
                f"exceeding limit {_MAX_ANCHORED_WINDOW}) failed local context "
                f"corroboration at word {word_list[idx]!r} (index {idx}): "
                f"full-span group {groups[idx]!r} != local probe {sub_orig!r} "
                f"group {local_group!r}"
            )

    return groups


def predict_span(
    lang: str,
    words: Iterable[str],
    voice: str | None = None,
) -> list[tuple[str, ...]]:
    """Predict MFA model phone sequences for a contiguous word span via eSpeak NG.

    Preserves full sentence context for the returned phones by mapping strictly
    from the full joined sentence output, while validating 1:1 word-to-group
    ownership rather than relying on equal group cardinality alone (which fails
    when a multi-word merge and a token expansion offset each other and silently
    shift word boundaries).

    Validation strategy and complexity tradeoff:
        - For spans up to ``_MAX_FULL_PREFIX_SPAN`` words, the full sentence,
          unique individual words, and every proper prefix and suffix are
          batched in a single ``EspeakBackend.phonemize(...)`` call. Individual
          word probes catch independent expansions/deletions, and prefix/suffix
          probes catch offsetting contextual merges and expansions while still
          accepting arbitrary natural context-dependent phone changes (e.g.
          French liaison, Spanish lenition, Korean assimilation) even across
          consecutive words. Worst-case input size is bounded O(n^2) for
          ``n <= _MAX_FULL_PREFIX_SPAN``.
        - For longer spans (``len(words) > _MAX_FULL_PREFIX_SPAN``), unbounded
          O(n^2) prefix expansion is avoided by running a linear O(n) pass over
          the full sentence, unique isolated words, and unique adjacent word
          pairs. Groups matching their isolated token act as anchors; contiguous
          context-changed runs are expanded to unchanged boundary anchors
          (skipping repeated identical isolated pronunciations) and validated
          with local window prefixes/suffixes only up to
          ``_MAX_ANCHORED_WINDOW``, keeping total work O(n). Unanchored
          context-changed windows exceeding that limit are rejected explicitly
          rather than guessing alignment.
        - Tradeoff: strict isolated-token equality alone is O(n) everywhere but
          would reject legitimate multi-word contextual phonology (e.g.
          consecutive Spanish spirantization) and can still be fooled if an
          unchanged homophone masks a shift. Exhaustive prefixes/suffixes allow
          natural contextual phonology everywhere but scale O(n^2) on unbounded
          spans. Combining bounded exhaustive prefixes/suffixes with O(n)
          anchored window validation preserves natural FR/ES/KO contextual
          phones and bounded computation, while explicitly rejecting uncertain
          ownership (subject only to the black-box limit that a purely holistic
          offsetting merge+split invisible to every proper sub-span cannot be
          distinguished by separator counts alone).

    Args:
        lang: Transcript language tag (ISO tag, dialect, MFA model name, or an
            arbitrary alias when ``voice`` is provided).
        words: Ordered iterable of single-token word strings forming the span.
        voice: Optional explicit eSpeak NG voice or alias (e.g. ``"fr-fr"``,
            ``"fr-be"``, ``"es"``, ``"es-419"``, ``"es-la"``, ``"ko"``).

    Returns:
        List of non-empty model phone tuples aligned 1:1 with ``words``.
    """
    if isinstance(words, (str, bytes)):
        raise TypeError("words must be an iterable of word strings, not str or bytes")

    spec = resolve_voice(lang, voice)

    word_list = list(words)
    if not word_list:
        return []

    query_words: list[str] = []
    for word in word_list:
        if not isinstance(word, str):
            raise ValueError(
                f"Invalid word {word!r} in span {word_list!r} for tag {lang!r}: "
                f"word must be a string"
            )
        stripped = word.strip()
        if (
            not stripped
            or "\n" in word
            or "\r" in word
            or any(ch.isspace() for ch in stripped)
        ):
            raise ValueError(
                f"Invalid word {word!r} in span {word_list!r} for tag {lang!r}: "
                f"span words must be non-empty single tokens without internal whitespace"
            )
        query_words.append(stripped)

    if len(query_words) <= _MAX_FULL_PREFIX_SPAN:
        groups = _validate_bounded_span_ownership(
            spec,
            word_list=word_list,
            query_words=query_words,
            lang=lang,
            voice=voice,
        )
    else:
        groups = _validate_long_span_ownership(
            spec,
            word_list=word_list,
            query_words=query_words,
            lang=lang,
            voice=voice,
        )

    return [
        map_espeak_pronunciation(
            spec.family,
            group,
            lang=lang,
            word=word,
            span=word_list,
        )
        for word, group in zip(word_list, groups)
    ]
