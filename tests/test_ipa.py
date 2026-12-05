"""Focused tests for model-specific phone-to-IPA mapping."""

from __future__ import annotations

import unicodedata

from kaldi_rust.ipa import (
    CONTROL_PHONES,
    ENGLISH_US_ARPA_TO_IPA,
    MODEL_IPA_TABLES,
    STOCK_MODELS,
    phone_to_ipa,
)


def test_english_us_arpa_all_69_entries() -> None:
    vowel_bases: dict[str, tuple[str, str]] = {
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
    consonants: dict[str, str] = {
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

    tested: set[str] = set()
    for base, (unstressed, stressed) in vowel_bases.items():
        for digit, prefix in (("0", ""), ("1", "ˈ"), ("2", "ˌ")):
            arpa = f"{base}{digit}"
            expected = f"{prefix}{unstressed if digit == '0' else stressed}"
            result = phone_to_ipa("english_us_arpa", arpa)
            assert result == expected
            assert result is not None and unicodedata.is_normalized("NFC", result)
            tested.add(arpa)

    for arpa, expected in consonants.items():
        result = phone_to_ipa("english_us_arpa", arpa)
        assert result == expected
        assert result is not None and unicodedata.is_normalized("NFC", result)
        tested.add(arpa)

    assert len(tested) == 69
    assert set(ENGLISH_US_ARPA_TO_IPA) == tested


def test_english_us_arpa_stress_contrasts_and_unknowns() -> None:
    assert phone_to_ipa("english_us_arpa", "AH0") == "ə"
    assert phone_to_ipa("english_us_arpa", "AH1") == "ˈʌ"
    assert phone_to_ipa("english_us_arpa", "AH2") == "ˌʌ"
    assert phone_to_ipa("english_us_arpa", "ER0") == "ɚ"
    assert phone_to_ipa("english_us_arpa", "ER1") == "ˈɝ"
    assert phone_to_ipa("english_us_arpa", "ER2") == "ˌɝ"
    assert phone_to_ipa("english_us_arpa", "AW0") == "aʊ"
    assert phone_to_ipa("english_us_arpa", "AW1") == "ˈaʊ"
    assert phone_to_ipa("english_us_arpa", "AW2") == "ˌaʊ"
    assert phone_to_ipa("english_us_arpa", "CH") == "tʃ"
    assert phone_to_ipa("english_us_arpa", "JH") == "dʒ"
    assert phone_to_ipa("english_us_arpa", "G") == "ɡ"
    assert phone_to_ipa("english_us_arpa", "R") == "ɹ"

    for invalid in (
        "AA",
        "AH",
        "ER",
        "AA3",
        "AH4",
        "aa1",
        "ah0",
        "b",
        "AA1_B",
        "T_E",
        "ʁ",
        "tɕ",
        "BOGUS",
    ):
        assert phone_to_ipa("english_us_arpa", invalid) is None


def test_silent_control_and_empty_symbols_return_none() -> None:
    assert STOCK_MODELS == frozenset(
        {"english_us_arpa", "french_mfa", "spanish_mfa", "korean_mfa"}
    )
    for model_name in STOCK_MODELS:
        for symbol in ("<eps>", "sil", "spn", "SIL", "SPN", "nsn", "<unk>", "", " "):
            assert phone_to_ipa(model_name, symbol) is None


def test_exact_stock_model_identifiers_reject_language_tags_and_variants() -> None:
    unknown_models = (
        "en",
        "fr",
        "es",
        "ko",
        "en-US",
        "fr-FR",
        "es-ES",
        "ko-KR",
        "english",
        "french",
        "spanish",
        "korean",
        "english_mfa",
        "english_us_mfa",
        "english_us_arpa_v3",
        "ENGLISH_US_ARPA",
        " english_us_arpa ",
        "french_cv",
        "spanish_spain_mfa",
        "korean_mfa_v3",
        "german_mfa",
        "",
    )
    for model_name in unknown_models:
        for phone in ("AA1", "a", "ʁ", "tɕ"):
            assert phone_to_ipa(model_name, phone) is None


def test_french_mfa_inventory_and_isolation() -> None:
    assert len(MODEL_IPA_TABLES["french_mfa"]) == 43
    for phone in (
        "a", "dʒ", "mʲ", "ts", "tʃ", "ø", "œ",
        "ɑ̃", "ɔ̃", "ɛ̃", "ɟ", "ɡ", "ɥ", "ɲ", "ʁ", "ʃ", "ʎ", "ʒ",
    ):
        result = phone_to_ipa("french_mfa", phone)
        assert result == phone
        assert result is not None and unicodedata.is_normalized("NFC", result)

    for foreign in ("AA1", "θ", "d̪", "tɕ", "g", "r", "BOGUS"):
        assert phone_to_ipa("french_mfa", foreign) is None


def test_spanish_mfa_inventory_nfc_and_isolation() -> None:
    assert len(MODEL_IPA_TABLES["spanish_mfa"]) == 44

    # Raw MFA spanish_mfa phones.txt uses NFD for nasalized vowels; normalize to NFC.
    nfd_cases = (
        ("a\u0303", "ã"),
        ("e\u0303", "ẽ"),
        ("i\u0303", "ĩ"),
        ("o\u0303", "õ"),
        ("u\u0303", "ũ"),
        ("c\u0327", "ç"),
    )
    for raw_nfd, expected_nfc in nfd_cases:
        out_from_nfd = phone_to_ipa("spanish_mfa", raw_nfd)
        out_from_nfc = phone_to_ipa("spanish_mfa", expected_nfc)
        assert out_from_nfd == expected_nfc
        assert out_from_nfc == expected_nfc
        assert out_from_nfd is not None and unicodedata.is_normalized("NFC", out_from_nfd)

    for phone in (
        "d̪", "t̪", "tʃ", "ɟʝ", "ɾ", "r",
        "β", "ð", "ɣ", "θ", "ɱ", "ɲ", "ʎ", "ʝ", "ɡ",
    ):
        result = phone_to_ipa("spanish_mfa", phone)
        assert result == phone
        assert result is not None and unicodedata.is_normalized("NFC", result)

    for foreign in ("AA1", "ʁ", "œ", "tɕ", "g", "BOGUS"):
        assert phone_to_ipa("spanish_mfa", foreign) is None


def test_korean_mfa_inventory_diacritics_and_isolation() -> None:
    assert len(MODEL_IPA_TABLES["korean_mfa"]) == 108
    for phone in (
        "bʲ", "bʷ", "cʰː", "c͈", "dʑʷ", "k̚", "k͈ʷ", "k͈ː", "mʲː",
        "p̚", "p͈ʲ", "p͈ʷ", "s͈ʷ", "tɕʰː", "tɕʷː", "tɕ͈ʷ", "tɕ͈ː",
        "t̚", "t͈ʲ", "ɕʰ", "ɕ͈", "ɡʷ", "ɨː", "ɭː", "ɸʷ", "ɾʲ", "ɾʷ",
        "ʌː", "ʎː", "βʷ",
    ):
        result = phone_to_ipa("korean_mfa", phone)
        assert result == phone
        assert result is not None and unicodedata.is_normalized("NFC", result)

    # Confirm NFC (not NFKC) preserves modifier letters rather than degrading them.
    assert phone_to_ipa("korean_mfa", "kʰ") == "kʰ"
    assert phone_to_ipa("korean_mfa", "mʲ") == "mʲ"
    assert phone_to_ipa("korean_mfa", "kʷ") == "kʷ"

    for foreign in ("AA1", "ʁ", "θ", "d̪", "tʃ", "g", "BOGUS"):
        assert phone_to_ipa("korean_mfa", foreign) is None


def test_all_table_entries_are_nfc_non_empty_and_round_trip() -> None:
    for model_name, table in MODEL_IPA_TABLES.items():
        assert model_name in STOCK_MODELS
        for phone, expected in table.items():
            assert phone not in CONTROL_PHONES
            assert isinstance(expected, str) and len(expected) > 0
            assert unicodedata.is_normalized("NFC", expected)
            assert phone_to_ipa(model_name, phone) == expected
