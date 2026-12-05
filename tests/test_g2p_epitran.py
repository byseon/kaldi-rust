"""Focused tests for Spanish (spa-Latn) Epitran G2P and MFA phone mapping."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from kaldi_rust import g2p_epitran


def _install_fake_epitran(
    monkeypatch: pytest.MonkeyPatch,
    mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    resolved_mapping = {} if mapping is None else mapping
    calls: dict[str, Any] = {"init": [], "words": []}

    class FakeEpitran:
        def __init__(self, code: str) -> None:
            calls["init"].append(code)

        def transliterate(self, word: str) -> str:
            calls["words"].append(word)
            return resolved_mapping.get(word, word)

    fake_module = types.ModuleType("epitran")
    fake_module.Epitran = FakeEpitran  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "epitran", fake_module)
    return calls


@pytest.mark.parametrize(
    "lang",
    [
        "es",
        "ES",
        "spa",
        "spa-Latn",
        "spa_Latn",
        "es-Latn",
        "spanish",
        "spanish_mfa",
        "spanish-mfa",
        "spanish_latin_america_mfa",
        "es-419",
        "es-MX",
        "es_CO",
    ],
)
def test_default_spanish_tags_resolve_to_spa_latn(
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
) -> None:
    calls = _install_fake_epitran(monkeypatch, {"chico": "t\u0283iko"})

    result = g2p_epitran.predict(lang, ["chico"])

    assert calls["init"] == ["spa-Latn"]
    assert result == {"chico": {("t\u0283", "i", "k", "o"): 1.0}}


def test_arbitrary_alias_and_dialect_override_with_explicit_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_epitran(monkeypatch, {"niño": "ni\u0272o"})

    alias_result = g2p_epitran.predict("speaker_es_alias", ["niño"], voice="spa-Latn")
    override_result = g2p_epitran.predict("es-ES", ["niño"], voice="spa-Latn")

    assert calls["init"] == ["spa-Latn"]
    assert alias_result == {"niño": {("n", "i", "\u0272", "o"): 1.0}}
    assert override_result == {"niño": {("n", "i", "\u0272", "o"): 1.0}}


@pytest.mark.parametrize(
    ("lang", "voice", "expected_fragment"),
    [
        ("fr", None, "fr"),
        ("fra-Latn", None, "fra-Latn"),
        ("en", None, "en"),
        ("eng-Latn", None, "eng-Latn"),
        ("ko", None, "ko"),
        ("kor-Hang", None, "kor-Hang"),
        ("es-ES", None, "es-ES"),
        ("spanish_spain_mfa", None, "spanish_spain_mfa"),
        ("spa-Latn-eu", None, "spa-Latn-eu"),
        ("spa-Cyrl", None, "spa-Cyrl"),
        ("custom_es_alias", None, "custom_es_alias"),
        ("es", "spa-Latn-eu", "spa-Latn-eu"),
        ("es", "spa-Cyrl", "spa-Cyrl"),
        ("es", "fra-Latn", "fra-Latn"),
        ("es", "es", "es"),
        ("es", "", "es"),
        ("", None, ""),
        ("   ", None, "   "),
    ],
)
def test_unsupported_languages_scripts_dialects_and_voices_raise_value_error(
    lang: str,
    voice: str | None,
    expected_fragment: str,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        g2p_epitran.predict(lang, ["hola"], voice=voice)

    message = str(exc_info.value)
    assert expected_fragment in message
    if lang.strip():
        assert lang in message


def test_empty_batch_validates_tag_without_initializing_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "epitran", None)

    assert g2p_epitran.predict("es", []) == {}
    with pytest.raises(ValueError, match="fra-Latn"):
        g2p_epitran.predict("fra-Latn", [])


def test_lazy_init_once_per_batch_and_deduplicates_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_epitran(
        monkeypatch,
        {"chico": "t\u0283iko", "todo": "todo", "niño": "ni\u0272o"},
    )

    result = g2p_epitran.predict("es", ["chico", "todo", "chico", "niño"])

    assert calls["init"] == ["spa-Latn"]
    assert calls["words"] == ["chico", "todo", "niño"]
    assert set(result) == {"chico", "todo", "niño"}

    # Reusing the same Epitran class across batches keeps a single instance.
    g2p_epitran.predict("spanish_mfa", ["todo"])
    assert calls["init"] == ["spa-Latn"]


def test_missing_optional_epitran_raises_helpful_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "epitran", None)

    with pytest.raises(ImportError, match="epitran") as exc_info:
        g2p_epitran.predict("es", ["hola"])

    assert "install epitran" in str(exc_info.value)


def test_compound_affricates_and_diacritics_preserved_via_longest_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_epitran(
        monkeypatch,
        {
            "chico": "t\u0283iko",
            "ocho_tie": "ot\u0361\u0283o",
            "ocho_lig": "o\u02a7o",
            "yo_affr": "\u025f\u029do",
            "yo_tie": "\u025f\u0361\u029do",
            "todo_plain": "todo",
            "todo_dental": "t\u032aod\u032ao",
            "nasal_nfd": "ka\u0303so\u0303n",
            "nasal_nfc": "k\u00e3s\u00f5n",
            "gato_ascii": "gato",
            "perro": "pero",
            "pero": "pe\u027eo",
            "stressed": "\u02c8t\u0283iko",
            "lenited": "\u03b2\u031e\u00f0\u031e\u0263\u031ec\u0327",
        },
    )

    result = g2p_epitran.predict(
        "es",
        [
            "chico",
            "ocho_tie",
            "ocho_lig",
            "yo_affr",
            "yo_tie",
            "todo_plain",
            "todo_dental",
            "nasal_nfd",
            "nasal_nfc",
            "gato_ascii",
            "perro",
            "pero",
            "stressed",
            "lenited",
        ],
    )

    assert result["chico"] == {("t\u0283", "i", "k", "o"): 1.0}
    assert result["ocho_tie"] == {("o", "t\u0283", "o"): 1.0}
    assert result["ocho_lig"] == {("o", "t\u0283", "o"): 1.0}
    assert result["yo_affr"] == {("\u025f\u029d", "o"): 1.0}
    assert result["yo_tie"] == {("\u025f\u029d", "o"): 1.0}
    assert result["todo_plain"] == {("t\u032a", "o", "d\u032a", "o"): 1.0}
    assert result["todo_dental"] == {("t\u032a", "o", "d\u032a", "o"): 1.0}
    assert result["nasal_nfd"] == {("k", "a\u0303", "s", "o\u0303", "n"): 1.0}
    assert result["nasal_nfc"] == {("k", "a\u0303", "s", "o\u0303", "n"): 1.0}
    assert result["gato_ascii"] == {("\u0261", "a", "t\u032a", "o"): 1.0}
    assert result["perro"] == {("p", "e", "r", "o"): 1.0}
    assert result["pero"] == {("p", "e", "\u027e", "o"): 1.0}
    assert result["stressed"] == {("t\u0283", "i", "k", "o"): 1.0}
    assert result["lenited"] == {("\u03b2", "\u00f0", "\u0263", "\u00e7"): 1.0}


def test_trans_list_fallback_merges_split_affricate_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTransListOnlyEpitran:
        def __init__(self, code: str) -> None:
            self.code = code

        def trans_list(self, word: str) -> list[str]:
            assert word == "chico"
            return ["t", "\u0283", "i", "k", "o"]

    fake_module = types.ModuleType("epitran")
    fake_module.Epitran = FakeTransListOnlyEpitran  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "epitran", fake_module)

    result = g2p_epitran.predict("es", ["chico"])
    assert result == {"chico": {("t\u0283", "i", "k", "o"): 1.0}}


@pytest.mark.parametrize(
    ("word", "ipa", "offending"),
    [
        ("hola@", "ola@", "@"),
        ("hola!", "ola!", "!"),
        ("rouge", "\u0281u\u0292", "\u0281"),
        ("bad_diacritic", "d\u0325o", "d\u0325"),
        ("bad_tilde", "x\u0303a", "x\u0303"),
        ("bad_tie_affricate", "t\u0361sa", "t\u0361s"),
        ("bad_affricate_diacritic", "t\u0283\u032ao", "t\u0283\u032a"),
    ],
)
def test_unknown_and_unsupported_compound_symbols_raise_value_error(
    monkeypatch: pytest.MonkeyPatch,
    word: str,
    ipa: str,
    offending: str,
) -> None:
    _install_fake_epitran(monkeypatch, {word: ipa})

    with pytest.raises(ValueError) as exc_info:
        g2p_epitran.predict("my_es_tag", [word], voice="spa-Latn")

    message = str(exc_info.value)
    assert "my_es_tag" in message
    assert word in message
    assert offending in message


@pytest.mark.parametrize(("word", "ipa"), [("", ""), ("   ", "   "), ("h", ""), ("stress", "\u02c8")])
def test_empty_word_or_empty_ipa_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
    word: str,
    ipa: str,
) -> None:
    _install_fake_epitran(monkeypatch, {word: ipa})

    with pytest.raises(ValueError) as exc_info:
        g2p_epitran.predict("es", [word])

    assert "es" in str(exc_info.value)


def test_all_spanish_mfa_inventory_phones_round_trip() -> None:
    for phone in sorted(g2p_epitran.SPANISH_MFA_PHONES):
        result = g2p_epitran.ipa_to_phones(phone)
        assert result == (phone,)
        assert result[0] in g2p_epitran.SPANISH_MFA_PHONES
        assert result[0] not in {"<eps>", "sil", "spn"}
