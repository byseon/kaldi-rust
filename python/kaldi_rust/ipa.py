"""Model-specific phone-to-IPA mapping for stock MFA acoustic models.

Supports only the four exact stock model identifiers:
- ``english_us_arpa`` (MFA english_us_arpa v3 / CMUdict 69-phone ARPABET inventory)
- ``french_mfa`` (43 speech phones)
- ``spanish_mfa`` (44 speech phones)
- ``korean_mfa`` (108 speech phones)

Conventions:
- No inference from language tags (e.g., ``"en"``, ``"fr"``, ``"es"``, ``"ko"``).
- Silent, control, and unknown symbols (including ``<eps>``, ``sil``, ``spn``) return ``None``
  so callers keep raw phone values intact.
- English stressed vowels prepend IPA primary (``ˈ``, U+02C8) or secondary (``ˌ``, U+02CC)
  stress directly in the phone-tier label, with ``AH0`` -> ``ə`` vs ``AH1/2`` -> ``ʌ`` and
  ``ER0`` -> ``ɚ`` vs ``ER1/2`` -> ``ɝ``.
- Output is normalized to Unicode NFC so combining diacritics and modifier letters are
  preserved without NFKC degradation.
- Compound symbols (affricates and diphthongs) are never split; one interval maps to one
  phone-tier IPA string. No U+0361 tie bars are added, matching MFA's native IPA inventories
  (``tʃ``, ``dʒ``, ``ts``, ``ɟʝ``, ``tɕ``, ``dʑ``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
import unicodedata

__all__ = [
    "CONTROL_PHONES",
    "ENGLISH_US_ARPA_TO_IPA",
    "MODEL_IPA_TABLES",
    "STOCK_MODELS",
    "phone_to_ipa",
    "resolve_phone_model",
]

CONTROL_PHONES: frozenset[str] = frozenset({"<eps>", "sil", "spn"})

_ENGLISH_STRESS_PREFIX: dict[str, str] = {
    "0": "",
    "1": "ˈ",
    "2": "ˌ",
}

# Official MFA english_us_arpa v3 / CMUdict vowel chart: base -> (unstressed, stressed)
_ENGLISH_VOWEL_BASES: dict[str, tuple[str, str]] = {
    "AA": ("ɑ", "ɑ"),
    "AE": ("æ", "æ"),
    "AH": ("ə", "ʌ"),
    "AO": ("ɔ", "ɔ"),
    "AW": ("aʊ", "aʊ"),
    "AY": ("aɪ", "aɪ"),
    "EH": ("ɛ", "ɛ"),
    "ER": ("ɚ", "ɝ"),
    "EY": ("eɪ", "eɪ"),
    "IH": ("ɪ", "ɪ"),
    "IY": ("i", "i"),
    "OW": ("oʊ", "oʊ"),
    "OY": ("ɔɪ", "ɔɪ"),
    "UH": ("ʊ", "ʊ"),
    "UW": ("u", "u"),
}

_ENGLISH_CONSONANTS: dict[str, str] = {
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}

# Verified MFA v3 speech phone inventories (excluding <eps>, sil, spn).
_FRENCH_MFA_PHONES: tuple[str, ...] = (
    "a", "b", "c", "d", "dʒ", "e", "f", "i", "j", "k", "l",
    "m", "mʲ", "n", "o", "p", "s", "t", "ts", "tʃ", "u", "v",
    "w", "y", "z", "ø", "ŋ", "œ", "ɑ", "ɑ̃", "ɔ", "ɔ̃", "ə",
    "ɛ", "ɛ̃", "ɟ", "ɡ", "ɥ", "ɲ", "ʁ", "ʃ", "ʎ", "ʒ",
)

# MFA spanish_mfa phones.txt stores nasal vowels as NFD (a\u0303 etc.); normalized to NFC here.
_SPANISH_MFA_PHONES: tuple[str, ...] = (
    "a", "ã", "b", "c", "d̪", "e", "ẽ", "f", "h", "i", "ĩ",
    "j", "k", "l", "m", "n", "o", "õ", "p", "r", "s", "tʃ",
    "t̪", "u", "ũ", "v", "w", "x", "z", "ç", "ð", "ŋ", "ɟ",
    "ɟʝ", "ɡ", "ɣ", "ɱ", "ɲ", "ɾ", "ʃ", "ʎ", "ʝ", "β", "θ",
)

_KOREAN_MFA_PHONES: tuple[str, ...] = (
    "b", "bʲ", "bʷ",
    "c", "cʰ", "cʰː", "c͈",
    "d", "dʑ", "dʑʷ", "dʲ", "dʷ",
    "e", "eː", "h", "i", "iː", "j",
    "k", "kʰ", "kʰː", "kʷ", "kʷː", "k̚", "k͈", "k͈ʷ", "k͈ː",
    "m", "mʲ", "mʲː", "mː", "n", "nː", "o", "oː",
    "p", "pʰ", "pʰː", "pʲ", "pʲː", "pʷ", "p̚", "p͈", "p͈ʲ", "p͈ʷ", "p͈ː",
    "s", "sʰ", "sʰː", "sʷ", "sː", "s͈", "s͈ʷ", "s͈ː",
    "t", "tɕ", "tɕʰ", "tɕʰː", "tɕʷ", "tɕʷː", "tɕː", "tɕ͈", "tɕ͈ʷ", "tɕ͈ː",
    "tʰ", "tʰː", "tʲ", "tʷ", "tʷː", "t̚", "t͈", "t͈ʲ", "t͈ː",
    "u", "uː", "w", "x", "ç", "ŋ", "ɐ", "ɕʰ", "ɕ͈", "ɛ", "ɛː",
    "ɟ", "ɡ", "ɡʷ", "ɣ", "ɥ", "ɦ", "ɨ", "ɨː", "ɭ", "ɭː", "ɰ",
    "ɲ", "ɸ", "ɸʷ", "ɾ", "ɾʲ", "ɾʷ", "ʌ", "ʌː", "ʎ", "ʎː", "ʝ",
    "β", "βʷ",
)


def _build_english_us_arpa_table() -> Mapping[str, str]:
    table: dict[str, str] = {
        arpa: unicodedata.normalize("NFC", ipa)
        for arpa, ipa in _ENGLISH_CONSONANTS.items()
    }
    for base, (unstressed, stressed) in _ENGLISH_VOWEL_BASES.items():
        for digit, prefix in _ENGLISH_STRESS_PREFIX.items():
            vowel = unstressed if digit == "0" else stressed
            table[f"{base}{digit}"] = unicodedata.normalize("NFC", f"{prefix}{vowel}")
    return MappingProxyType(table)


def _build_identity_ipa_table(phones: tuple[str, ...]) -> Mapping[str, str]:
    table: dict[str, str] = {}
    for phone in phones:
        if phone in CONTROL_PHONES:
            continue
        nfc = unicodedata.normalize("NFC", phone)
        table[nfc] = nfc
    return MappingProxyType(table)


ENGLISH_US_ARPA_TO_IPA: Mapping[str, str] = _build_english_us_arpa_table()

MODEL_IPA_TABLES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "english_us_arpa": ENGLISH_US_ARPA_TO_IPA,
        "french_mfa": _build_identity_ipa_table(_FRENCH_MFA_PHONES),
        "spanish_mfa": _build_identity_ipa_table(_SPANISH_MFA_PHONES),
        "korean_mfa": _build_identity_ipa_table(_KOREAN_MFA_PHONES),
    }
)

STOCK_MODELS: frozenset[str] = frozenset(MODEL_IPA_TABLES)

_STOCK_MODELS_BY_INVENTORY: Mapping[frozenset[str], str] = MappingProxyType(
    {
        frozenset(table): model_name
        for model_name, table in MODEL_IPA_TABLES.items()
    }
)


def resolve_phone_model(symbols: Iterable[str] | None) -> str | None:
    """Resolve a canonical stock model ID from an acoustic model's symbol inventory.

    Compares the exact NFC-normalized set of non-control speech symbols (excluding
    ``CONTROL_PHONES``) against the four stock tables in ``MODEL_IPA_TABLES``.
    Returns the canonical model ID on an exact match, or ``None`` otherwise.
    """
    if symbols is None or isinstance(symbols, (str, bytes, bytearray)):
        return None
    try:
        iterator = iter(symbols)
    except TypeError:
        return None
    speech_symbols: set[str] = set()
    for symbol in iterator:
        if not isinstance(symbol, str):
            return None
        if symbol in CONTROL_PHONES:
            continue
        normalized = unicodedata.normalize("NFC", symbol)
        if normalized not in CONTROL_PHONES:
            speech_symbols.add(normalized)
    return _STOCK_MODELS_BY_INVENTORY.get(frozenset(speech_symbols))


def phone_to_ipa(model_name: str | None, phone: str) -> str | None:
    """Return NFC IPA display text for a verified stock model phone, or ``None``.

    Only the four exact stock model identifiers in ``STOCK_MODELS`` are accepted.
    Silent, control, and unknown phones return ``None`` without altering the caller's
    raw phone label.
    """
    if not isinstance(model_name, str) or not isinstance(phone, str):
        return None
    table = MODEL_IPA_TABLES.get(model_name)
    if table is None or not phone or phone in CONTROL_PHONES:
        return None
    ipa = table.get(phone)
    if ipa is not None:
        return ipa
    normalized = unicodedata.normalize("NFC", phone)
    if normalized != phone:
        return table.get(normalized)
    return None
