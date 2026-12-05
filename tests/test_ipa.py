"""Focused tests for model-specific phone-to-IPA mapping."""

from __future__ import annotations

import unicodedata

from kaldi_rust.ipa import (
    CONTROL_PHONES,
    ENGLISH_US_ARPA_TO_IPA,
    MODEL_IPA_TABLES,
    STOCK_MODELS,
    phone_to_ipa,
    resolve_phone_model,
)


def test_it_vxc_acoustic17_inventory_compounds_and_isolation() -> None:
    from kaldi_rust.ipa import resolve_phone_model

    expected_phones: tuple[str, ...] = (
        "a", "aː", "b", "bv", "bː", "d", "dz", "dzː", "dʒ", "dʒː", "dː",
        "e", "eː", "f", "fː", "i", "iː", "j", "k", "kː", "l", "lː",
        "m", "mː", "n", "nː", "o", "oː", "p", "pː", "r", "rː", "s", "sː",
        "t", "ts", "tsː", "tz", "tʃ", "tʃː", "tː", "u", "uː", "v", "vː",
        "w", "z", "ŋ", "ɔ", "ɛ", "ɛː", "ɡ", "ɡː", "ɲ", "ɲː", "ʃ", "ʃː",
        "ʎ", "ʎː", "ʒ",
    )
    assert len(expected_phones) == 60
    assert "it_vxc_acoustic17" in STOCK_MODELS
    table = MODEL_IPA_TABLES["it_vxc_acoustic17"]
    assert len(table) == 60
    assert set(table) == set(expected_phones)

    for phone in expected_phones:
        result = phone_to_ipa("it_vxc_acoustic17", phone)
        assert result == phone
        assert result is not None and unicodedata.is_normalized("NFC", result)

    for compound in ("bv", "tz", "dz", "dzː", "dʒ", "dʒː", "ts", "tsː", "tʃ", "tʃː"):
        assert phone_to_ipa("it_vxc_acoustic17", compound) == compound

    for long_phone in (
        "aː", "bː", "dː", "eː", "fː", "iː", "kː", "lː", "mː", "nː",
        "oː", "pː", "rː", "sː", "tː", "uː", "vː", "ɛː", "ɡː", "ɲː",
        "ʃː", "ʎː",
    ):
        assert phone_to_ipa("it_vxc_acoustic17", long_phone) == long_phone

    assert resolve_phone_model(expected_phones) == "it_vxc_acoustic17"
    assert (
        resolve_phone_model(("<eps>", "sil", "spn", *expected_phones))
        == "it_vxc_acoustic17"
    )
    assert resolve_phone_model(expected_phones[:-1]) is None
    assert resolve_phone_model((*expected_phones, "ʁ")) is None

    for symbol in ("<eps>", "sil", "spn", "", "AA1", "g", "ɔː", "ʁ", "θ", "tɕ", "BOGUS"):
        assert phone_to_ipa("it_vxc_acoustic17", symbol) is None

    assert "italian_cv" not in MODEL_IPA_TABLES
    assert "italian_cv" not in STOCK_MODELS
    for unknown_model in (
        "italian_cv",
        "it",
        "it-IT",
        "italian",
        "italian_mfa",
        "IT_VXC_ACOUSTIC17",
    ):
        for phone in ("a", "aː", "bv", "tz", "tʃː", "ɡ"):
            assert phone_to_ipa(unknown_model, phone) is None


def test_resolve_phone_model_ignores_kaldi_disambiguation_symbols() -> None:
    from kaldi_rust.ipa import CONTROL_PHONES, MODEL_IPA_TABLES, phone_to_ipa

    it_phones = list(MODEL_IPA_TABLES["it_vxc_acoustic17"])
    disambig = [f"#{idx}" for idx in range(7)]
    assert (
        resolve_phone_model([*CONTROL_PHONES, *it_phones, *disambig])
        == "it_vxc_acoustic17"
    )

    for model_name, table in MODEL_IPA_TABLES.items():
        assert (
            resolve_phone_model([*CONTROL_PHONES, *table, "#0", "#6", "#12"])
            == model_name
        )
        for sym in (*disambig, "#12"):
            assert phone_to_ipa(model_name, sym) is None

    assert resolve_phone_model([*CONTROL_PHONES, *disambig]) is None
    assert (
        resolve_phone_model([*CONTROL_PHONES, *it_phones, *disambig, "extra_phone"])
        is None
    )
    assert resolve_phone_model([*CONTROL_PHONES, *it_phones[:-1], *disambig]) is None

    invalid_symbols = (
        "#",
        "#abc",
        "#0a",
        "#1_2",
        "#1 ",
        "#1\n",
        " #1",
        "##1",
        "#\u0660",
        "#\uff10",
        "#\u00b2",
        "#1\uff10",
        "\uff030",
    )
    for bad in invalid_symbols:
        assert resolve_phone_model([*CONTROL_PHONES, *it_phones, bad]) is None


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
        {
            "it_vxc_acoustic17",
            "english_us_arpa",
            "french_mfa",
            "spanish_mfa",
            "korean_mfa",
            "japanese_mfa",
            "mandarin_mfa",
        }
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
        "ja",
        "zh",
        "en-US",
        "fr-FR",
        "es-ES",
        "ko-KR",
        "ja-JP",
        "zh-CN",
        "english",
        "french",
        "spanish",
        "korean",
        "japanese",
        "mandarin",
        "english_mfa",
        "english_us_mfa",
        "english_us_arpa_v3",
        "ENGLISH_US_ARPA",
        " english_us_arpa ",
        "french_cv",
        "spanish_spain_mfa",
        "korean_mfa_v3",
        "japanese_mfa_v3",
        "japanese_mfa.zip",
        "mandarin_mfa_v3",
        "mandarin_china_mfa",
        "german_mfa",
        "",
    )
    for model_name in unknown_models:
        for phone in ("AA1", "a", "ʁ", "tɕ", "ɯ̥", "aj˨˩˦"):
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


def test_japanese_mfa_inventory_length_devoicing_and_isolation() -> None:
    assert len(MODEL_IPA_TABLES["japanese_mfa"]) == 83
    for phone in (
        "aː", "bʲː", "dz", "dzː", "dʑ", "dʑː", "i̥", "kː", "mʲː",
        "ts", "tsː", "tɕ", "tɕː", "vʲ", "ç", "çː", "ɡː", "ɨ̥",
        "ɯː", "ɯ̥", "ɰ̃", "ɴː", "ɸʲː", "ɾʲː", "ʑ", "ʔ",
    ):
        result = phone_to_ipa("japanese_mfa", phone)
        assert result == phone
        assert result is not None and unicodedata.is_normalized("NFC", result)

    # NFD c-cedilla normalizes to NFC; modifier letters stay intact (NFC, not NFKC).
    assert phone_to_ipa("japanese_mfa", "c\u0327") == "ç"
    assert phone_to_ipa("japanese_mfa", "c\u0327ː") == "çː"
    assert phone_to_ipa("japanese_mfa", "ɾʲː") == "ɾʲː"

    for foreign in ("AA1", "u", "f", "l", "r", "g", "tʃ", "kʰ", "a˥", "BOGUS"):
        assert phone_to_ipa("japanese_mfa", foreign) is None


def test_mandarin_mfa_inventory_tones_diphthongs_and_isolation() -> None:
    assert len(MODEL_IPA_TABLES["mandarin_mfa"]) == 142
    for phone in (
        "a", "a˥", "a˥˩", "a˧", "a˧˥", "a˨˩˦", "a˩",
        "aj", "aj˥", "aj˥˩", "aj˧", "aj˧˥", "aj˨˩˦", "aj˩",
        "aw˨˩˦", "ej˧˥", "ow˥˩", "i˨˩˦", "u˥", "y˧˥", "ə˩",
        "m̩", "m̩˧˥", "m̩˨˩˦", "n̩˥˩", "n̩˧˥", "n̩˨˩˦",
        "z̩", "z̩˨˩˦", "ŋ", "ŋ̍", "ŋ̍˧˥", "ʐ̩", "ʐ̩˥˩",
        "kʰ", "kʷ", "pʲ", "tsʰ", "tɕʰ", "tɕʷ", "ʈʂ", "ʈʂʰ", "ɕʷ", "ɻ", "ʔ",
    ):
        result = phone_to_ipa("mandarin_mfa", phone)
        assert result == phone
        assert result is not None and unicodedata.is_normalized("NFC", result)

    for foreign in (
        "AA1", "a1", "aː", "i̥", "m̩˩", "n̩", "n̩˥",
        "z", "ŋ̍˥", "b", "d", "ɡ", "tʃ", "BOGUS",
    ):
        assert phone_to_ipa("mandarin_mfa", foreign) is None


def test_all_table_entries_are_nfc_non_empty_and_round_trip() -> None:
    assert {name: len(table) for name, table in MODEL_IPA_TABLES.items()} == {
        "it_vxc_acoustic17": 60,
        "english_us_arpa": 69,
        "french_mfa": 43,
        "spanish_mfa": 44,
        "korean_mfa": 108,
        "japanese_mfa": 83,
        "mandarin_mfa": 142,
    }
    for model_name, table in MODEL_IPA_TABLES.items():
        assert model_name in STOCK_MODELS
        assert resolve_phone_model([*CONTROL_PHONES, *table]) == model_name
        assert resolve_phone_model(list(table)[:-1]) is None
        assert resolve_phone_model([*table, "BOGUS"]) is None
        for phone, expected in table.items():
            assert phone not in CONTROL_PHONES
            assert isinstance(expected, str) and len(expected) > 0
            assert unicodedata.is_normalized("NFC", expected)
            assert phone_to_ipa(model_name, phone) == expected

    jp_nfd = [
        "c\u0327" if p == "ç" else "c\u0327ː" if p == "çː" else p
        for p in MODEL_IPA_TABLES["japanese_mfa"]
    ]
    assert resolve_phone_model(["<eps>", "sil", "spn", *jp_nfd]) == "japanese_mfa"
    assert resolve_phone_model("japanese_mfa") is None
    assert resolve_phone_model("mandarin_mfa") is None
