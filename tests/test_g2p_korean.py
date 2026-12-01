"""Focused tests for Korean g2pk2 G2P conversion and MFA phone mapping."""

from __future__ import annotations

import sys
import types
import unicodedata
from typing import Any

import pytest

from kaldi_rust import g2p_korean


def _install_fake_g2pk2(
    monkeypatch: pytest.MonkeyPatch,
    mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    resolved_mapping = {} if mapping is None else mapping
    calls: dict[str, Any] = {"init": 0, "words": []}

    class FakeG2p:
        def __init__(self) -> None:
            calls["init"] += 1

        def __call__(self, text: str) -> str:
            calls["words"].append(text)
            return resolved_mapping.get(text, text)

    fake_module = types.ModuleType("g2pk2")
    fake_module.G2p = FakeG2p  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "g2pk2", fake_module)
    return calls


@pytest.mark.parametrize(
    "lang",
    [
        "ko",
        "KO",
        "kor",
        "ko-KR",
        "ko_kr",
        "ko-Hang",
        "kor-Hang",
        "korean",
        "korean_mfa",
        "korean-mfa",
    ],
)
def test_default_korean_tags_resolve_and_predict(
    monkeypatch: pytest.MonkeyPatch,
    lang: str,
) -> None:
    _install_fake_g2pk2(monkeypatch, {"국물": "궁물"})

    result = g2p_korean.predict(lang, ["국물"])

    assert result == {"국물": {("k", "u", "\u014b", "m", "u", "\u026d"): 1.0}}


def test_arbitrary_alias_with_explicit_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_g2pk2(monkeypatch, {"한국어": "한구거"})

    result = g2p_korean.predict("speaker_kr_alias", ["한국어"], voice="ko")

    assert result == {
        "한국어": {("h", "\u0250", "n", "\u0261", "u", "\u0261", "\u028c"): 1.0}
    }


@pytest.mark.parametrize(
    ("lang", "voice", "expected_fragment"),
    [
        ("en", None, "en"),
        ("es", None, "es"),
        ("fr", None, "fr"),
        ("ko-KP", None, "ko-KP"),
        ("custom_ko_alias", None, "custom_ko_alias"),
        ("ko", "es", "es"),
        ("ko", "ko-KP", "ko-KP"),
        ("ko", "", "ko"),
        ("", None, ""),
        ("   ", None, "   "),
    ],
)
def test_unsupported_codes_and_dialects_raise_value_error(
    lang: str,
    voice: str | None,
    expected_fragment: str,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        g2p_korean.predict(lang, ["국물"], voice=voice)

    message = str(exc_info.value)
    assert expected_fragment in message
    if lang.strip():
        assert lang in message


def test_empty_batch_validates_tag_without_initializing_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "g2pk2", None)

    assert g2p_korean.predict("ko", []) == {}
    with pytest.raises(ValueError, match="ko-KP"):
        g2p_korean.predict("ko-KP", [])


def test_lazy_init_once_per_batch_and_deduplicates_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_g2pk2(
        monkeypatch,
        {"국물": "궁물", "한국어": "한구거", "시간": "시간"},
    )

    result = g2p_korean.predict("ko", ["국물", "한국어", "국물", "시간"])

    assert calls["init"] == 1
    assert calls["words"] == ["국물", "한국어", "시간"]
    assert set(result) == {"국물", "한국어", "시간"}

    # Subsequent batch with the same resolved voice reuses the initialized G2p.
    g2p_korean.predict("korean_mfa", ["국물"])
    assert calls["init"] == 1


def test_missing_optional_g2pk2_raises_helpful_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "g2pk2", None)

    with pytest.raises(ImportError, match="g2pk2") as exc_info:
        g2p_korean.predict("ko", ["한국어"])

    assert "install g2pk2" in str(exc_info.value)


def test_liaison_and_nasalization_outputs_both_pre_and_post_g2pk2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pre-assimilated g2pk2 output vs unassimilated post-g2pk2 Hangul should
    # yield identical MFA phone sequences for liaison and nasalization.
    _install_fake_g2pk2(
        monkeypatch,
        {
            "한국어": "한구거",
            "국물": "궁물",
            "입만": "임만",
            "꽃만": "꼰만",
            "국립": "궁닙",
            "종로": "종노",
            "미등록어절": "미등노거절",
        },
    )
    pre = g2p_korean.predict(
        "ko",
        ["한국어", "국물", "입만", "꽃만", "국립", "종로", "미등록어절"],
    )

    # Identity stub forces post-g2pk2 boundary liaison/nasalization handling.
    _install_fake_g2pk2(monkeypatch, {})
    post = g2p_korean.predict(
        "ko",
        ["한국어", "국물", "입만", "꽃만", "국립", "종로", "미등록어절"],
    )

    assert pre == post
    assert pre["한국어"] == {("h", "\u0250", "n", "\u0261", "u", "\u0261", "\u028c"): 1.0}
    assert pre["국물"] == {("k", "u", "\u014b", "m", "u", "\u026d"): 1.0}
    assert pre["입만"] == {("i", "m", "m", "\u0250", "n"): 1.0}
    assert pre["꽃만"] == {("k\u0348", "o", "n", "m", "\u0250", "n"): 1.0}
    assert pre["국립"] == {("k", "u", "\u014b", "\u0272", "i", "p\u031a"): 1.0}
    assert pre["종로"] == {("t\u0255", "o", "\u014b", "n", "o"): 1.0}
    assert pre["미등록어절"] == {
        (
            "m",
            "i",
            "d",
            "\u0268",
            "\u014b",
            "n",
            "o",
            "\u0261",
            "\u028c",
            "d\u0291",
            "\u028c",
            "\u026d",
        ): 1.0
    }


def test_complex_coda_and_ng_h_liaison_boundaries() -> None:
    # Coda ㅇ (ŋ) must not link across ㅇ onset.
    assert g2p_korean.hangul_to_phones("강아지") == (
        "k",
        "\u0250",
        "\u014b",
        "\u0250",
        "d\u0291",
        "i",
    )
    # Coda ㅎ deletes before ㅇ onset; ㄶ/ㅀ drop ㅎ and link ㄴ/ㄹ.
    assert g2p_korean.hangul_to_phones("좋아") == ("t\u0255", "o", "\u0250")
    assert g2p_korean.hangul_to_phones("많아") == ("m", "\u0250", "n", "\u0250")
    assert g2p_korean.hangul_to_phones("싫어") == ("\u0255\u02b0", "i", "\u027e", "\u028c")
    # Complex coda splits across vowel onset.
    assert g2p_korean.hangul_to_phones("닭이") == ("t", "\u0250", "\u026d", "\u0261", "i")
    assert g2p_korean.hangul_to_phones("값이") == ("k", "\u0250", "p\u031a", "\u0255\u0348", "i")


def test_palatalization_voicing_geminate_liquids_and_diphthongs() -> None:
    # Palatalization of ㅅ, ㅆ, ㄴ, ㅎ, ㄹ before i/j/ɥ.
    assert g2p_korean.hangul_to_phones("시간") == ("\u0255\u02b0", "i", "\u0261", "\u0250", "n")
    assert g2p_korean.hangul_to_phones("씨앋") == ("\u0255\u0348", "i", "\u0250", "t\u031a")
    assert g2p_korean.hangul_to_phones("함니다") == ("h", "\u0250", "m", "\u0272", "i", "d", "\u0250")
    assert g2p_korean.hangul_to_phones("힘") == ("\u00e7", "i", "m")
    assert g2p_korean.hangul_to_phones("우리") == ("u", "\u027e\u02b2", "i")

    # Geminate liquids (plain vs palatalized).
    assert g2p_korean.hangul_to_phones("실라") == (
        "\u0255\u02b0",
        "i",
        "\u026d",
        "\u026d",
        "\u0250",
    )
    assert g2p_korean.hangul_to_phones("빨리") == (
        "p\u0348",
        "\u0250",
        "\u028e",
        "\u028e",
        "i",
    )

    # Intervocalic voicing vs voiceless after obstruent coda; syllable-initial 디/티 stay stops.
    assert g2p_korean.hangul_to_phones("대화") == ("t", "\u025b", "\u0266", "w", "\u0250")
    assert g2p_korean.hangul_to_phones("밥도") == ("p", "\u0250", "p\u031a", "t", "o")
    assert g2p_korean.hangul_to_phones("반도") == ("p", "\u0250", "n", "d", "o")
    assert g2p_korean.hangul_to_phones("디귿") == ("t", "i", "\u0261", "\u0268", "t\u031a")
    assert g2p_korean.hangul_to_phones("티") == ("t\u02b0", "i")
    assert g2p_korean.hangul_to_phones("가치") == ("k", "\u0250", "t\u0255\u02b0", "i")
    assert g2p_korean.hangul_to_phones("같이") == ("k", "\u0250", "t\u0255\u02b0", "i")

    # Diphthongs and NFD decomposed Hangul input.
    assert g2p_korean.hangul_to_phones("의사") == ("\u0270", "i", "s\u02b0", "\u0250")
    assert g2p_korean.hangul_to_phones("위험") == ("\u0265", "i", "\u0266", "\u028c", "m")
    nfd_hangul = unicodedata.normalize("NFD", "한구거")
    assert g2p_korean.hangul_to_phones(nfd_hangul) == (
        "h",
        "\u0250",
        "n",
        "\u0261",
        "u",
        "\u0261",
        "\u028c",
    )


@pytest.mark.parametrize(
    ("word", "offending"),
    [
        ("한@국", "@"),
        ("한국!", "!"),
        ("한ㄱ국", "ㄱ"),
        ("hello", "h"),
        ("漢字", "漢"),
    ],
)
def test_unknown_symbols_raise_value_error_with_tag_word_and_symbol(
    monkeypatch: pytest.MonkeyPatch,
    word: str,
    offending: str,
) -> None:
    _install_fake_g2pk2(monkeypatch, {})

    with pytest.raises(ValueError) as exc_info:
        g2p_korean.predict("my_ko_tag", [word], voice="ko")

    message = str(exc_info.value)
    assert "my_ko_tag" in message
    assert word in message
    assert offending in message


@pytest.mark.parametrize("bad_word", ["", "   "])
def test_empty_word_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
    bad_word: str,
) -> None:
    _install_fake_g2pk2(monkeypatch, {})

    with pytest.raises(ValueError) as exc_info:
        g2p_korean.predict("ko", [bad_word])

    assert "ko" in str(exc_info.value)


def test_all_jamo_combinations_emit_only_korean_mfa_inventory_phones() -> None:
    # Sweep every onset, vowel, and coda to guarantee inventory compliance.
    samples: list[str] = []
    for onset_idx in range(19):
        samples.append(chr(0xAC00 + (onset_idx * 21 + 0) * 28))
        samples.append(chr(0xAC00 + (onset_idx * 21 + 20) * 28))
    for vowel_idx in range(21):
        samples.append(chr(0xAC00 + (11 * 21 + vowel_idx) * 28))
    for coda_idx in range(1, 28):
        syl = chr(0xAC00 + (0 * 21 + 0) * 28 + coda_idx)
        samples.extend([syl, syl + "아", syl + "이", syl + "마", syl + "라"])

    for sample in samples:
        phones = g2p_korean.hangul_to_phones(sample)
        assert phones
        assert all(phone in g2p_korean.KOREAN_MFA_PHONES for phone in phones)
        assert not (set(phones) & {"<eps>", "sil", "spn"})
