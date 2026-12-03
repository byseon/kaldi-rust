"""Tests for the eSpeak NG G2P adapter (French, Spanish, Korean)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from kaldi_rust import g2p_espeak


@pytest.fixture(autouse=True)
def _reset_espeak_cache() -> None:
    g2p_espeak.clear_backend_cache()
    yield
    g2p_espeak.clear_backend_cache()


class _FakeSeparator:
    def __init__(
        self,
        word: str = " ",
        syllable: str | None = None,
        phone: str | None = None,
    ) -> None:
        self.word = word
        self.syllable = syllable
        self.phone = phone


class _FakeEspeakWrapper:
    _ESPEAK_LIBRARY: Any = None
    data_path: Any = None
    library_calls: list[Any] = []
    data_path_calls: list[Any] = []

    @classmethod
    def reset(cls, *, initial_library: Any = None, initial_data_path: Any = None) -> None:
        cls._ESPEAK_LIBRARY = initial_library
        cls.data_path = initial_data_path
        cls.library_calls = []
        cls.data_path_calls = []

    @classmethod
    def set_library(cls, library: Any) -> None:
        cls.library_calls.append(library)
        cls._ESPEAK_LIBRARY = library

    @classmethod
    def set_data_path(cls, data_path: Any) -> None:
        cls.data_path_calls.append(data_path)
        cls.data_path = data_path


def _make_fake_backend_cls(
    *,
    supported: dict[str, str],
    pronunciations: dict[tuple[str, str], str],
    fail_data_paths: set[str] | None = None,
) -> type:
    fail_paths = fail_data_paths or set()

    class _FakeEspeakBackend:
        instances: list[_FakeEspeakBackend] = []
        observed_env_paths: list[str | None] = []
        observed_libraries: list[Any] = []

        @classmethod
        def supported_languages(cls) -> dict[str, str]:
            env_path = os.environ.get("ESPEAK_DATA_PATH")
            cls.observed_env_paths.append(env_path)
            cls.observed_libraries.append(_FakeEspeakWrapper._ESPEAK_LIBRARY)
            if env_path in fail_paths:
                raise RuntimeError(f"failed to initialize espeak data at {env_path}")
            return dict(supported)

        def __init__(self, language: str, *, with_stress: bool = False) -> None:
            self.language = language
            self.with_stress = with_stress
            self.calls: list[tuple[list[str], _FakeSeparator, bool]] = []
            self.__class__.instances.append(self)

        def phonemize(
            self,
            words: list[str],
            *,
            separator: _FakeSeparator,
            strip: bool = False,
        ) -> list[str]:
            self.calls.append((list(words), separator, strip))
            self.__class__.observed_env_paths.append(os.environ.get("ESPEAK_DATA_PATH"))
            self.__class__.observed_libraries.append(_FakeEspeakWrapper._ESPEAK_LIBRARY)
            return [pronunciations[(self.language, w)] for w in words]

    return _FakeEspeakBackend


# ---------------------------------------------------------------------------
# Voice and language tag resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lang", "voice", "expected_family", "expected_voice"),
    [
        ("fr", None, "fr", "fr-fr"),
        ("fra", None, "fr", "fr-fr"),
        ("FR_FR", None, "fr", "fr-fr"),
        ("french_mfa", None, "fr", "fr-fr"),
        ("fr-be", None, "fr", "fr-be"),
        ("fr-ch", None, "fr", "fr-ch"),
        ("fr-CA", None, "fr", "fr-fr"),
        ("fr", "fr-be", "fr", "fr-be"),
        ("fr", "fr", "fr", "fr-fr"),
        ("es", None, "es", "es"),
        ("es-ES", None, "es", "es"),
        ("spanish_mfa", None, "es", "es"),
        ("spanish_spain_mfa", None, "es", "es"),
        ("es-419", None, "es", "es-419"),
        ("es-la", None, "es", "es-419"),
        ("es-MX", None, "es", "es-419"),
        ("spanish_latin_america_mfa", None, "es", "es-419"),
        ("es", "es-419", "es", "es-419"),
        ("es", "es-la", "es", "es-419"),
        ("es", "es-es", "es", "es"),
        ("ko", None, "ko", "ko"),
        ("ko-KR", None, "ko", "ko"),
        ("korean_mfa", None, "ko", "ko"),
        ("ko", "ko-kr", "ko", "ko"),
        # Arbitrary transcript aliases paired with an explicit voice
        ("l2", "fr-fr", "fr", "fr-fr"),
        ("custom_latam", "es-la", "es", "es-419"),
        ("spk_kr", "ko", "ko", "ko"),
    ],
)
def test_resolve_voice_valid(
    lang: str,
    voice: str | None,
    expected_family: str,
    expected_voice: str,
) -> None:
    spec = g2p_espeak.resolve_voice(lang, voice)
    assert spec.family == expected_family
    assert spec.voice == expected_voice
    assert expected_voice in spec.candidates


@pytest.mark.parametrize(
    ("lang", "voice"),
    [
        ("", None),
        ("   ", "fr-fr"),
        ("custom_alias", None),
        ("de", None),
        ("en", None),
        ("en-us", None),
        ("ja", None),
        ("fr", ""),
        ("fr", "   "),
        ("fr", "de"),
        ("fr", "en-us"),
        ("fr", "fr-ca"),
        ("es", "es-zz"),
        ("custom_alias", "de"),
        # Cross-family conflicts
        ("fr", "es"),
        ("es", "fr-fr"),
        ("ko", "es-419"),
        ("en", "fr-fr"),
        ("de", "ko"),
    ],
)
def test_resolve_voice_rejects_unsupported_combinations(
    lang: str,
    voice: str | None,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.resolve_voice(lang, voice)
    message = str(exc_info.value)
    assert repr(lang) in message


# ---------------------------------------------------------------------------
# Real bundled library samples and phonetic mappings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "word", "raw_ipa", "expected"),
    [
        # Real bundled eSpeak NG samples
        (
            "ko",
            "감사합니다",
            "ɡ|ɐ|m|s|ɐ|h|ɐ|p|n|i|d|ɐ",
            ("ɡ", "ɐ", "m", "s", "ɐ", "h", "ɐ", "p", "n", "i", "d", "ɐ"),
        ),
        ("ko", "서사", "s|ʌ|s|ɐ", ("s", "ʌ", "s", "ɐ")),
        ("ko", "국물", "ɡ|u|q|m|u|ɫ", ("ɡ", "u", "k\u031a", "m", "u", "\u026d")),
        ("ko", "옷이", "o|s|i", ("o", "s", "i")),
        ("fr", "bonjour", "b|ɔ̃|ʒ|u|ʁ", ("b", "\u0254\u0303", "\u0292", "u", "\u0281")),
        (
            "es",
            "microplásticos",
            "m|i|k|ɾ|o|p|l|a|s|t|i|k|o|s",
            (
                "m",
                "i",
                "k",
                "\u027e",
                "o",
                "p",
                "l",
                "a",
                "s",
                "t\u032a",
                "i",
                "k",
                "o",
                "s",
            ),
        ),
    ],
)
def test_map_bundled_samples_exact(
    family: str,
    word: str,
    raw_ipa: str,
    expected: tuple[str, ...],
) -> None:
    phones = g2p_espeak.map_espeak_pronunciation(family, raw_ipa, lang=family, word=word)
    assert phones == expected
    assert set(phones).issubset(g2p_espeak.MODEL_PHONES[family])
    assert not ({"<eps>", "sil", "spn"} & set(phones))


def test_french_equivalents_longest_groups_and_marks() -> None:
    # /œ̃/ -> /ɛ̃/, length marks collapsed, stress stripped, tie bar handled,
    # native mʲ/tʃ/dʒ/ts preserved, dz split, weak schwa ᵊ -> ə, ASCII g -> ɡ.
    assert g2p_espeak.map_espeak_pronunciation(
        "fr", "p|a|ʁ|f|ˈœ̃ː", lang="fr", word="parfum"
    ) == ("p", "a", "\u0281", "f", "\u025b\u0303")
    assert g2p_espeak.map_espeak_pronunciation(
        "fr", "ˈp|ɛː|ʁ|ᵊ", lang="fr", word="père"
    ) == ("p", "\u025b", "\u0281", "\u0259")
    assert g2p_espeak.map_espeak_pronunciation(
        "fr", "mʲ|t͡ʃ|d͡ʒ|ts|dz|g|ʀ", lang="fr", word="mix"
    ) == ("m\u02b2", "t\u0283", "d\u0292", "ts", "d", "z", "\u0261", "\u0281")
    # Multi-subword output for hyphenated words concatenates into one tuple.
    assert g2p_espeak.map_espeak_pronunciation(
        "fr", "p|ø t|ɛ|t|ʁ", lang="fr", word="peut-être"
    ) == ("p", "\u00f8", "t", "\u025b", "t", "\u0281")


def test_spanish_dental_longest_groups_approximants_and_diphthongs() -> None:
    # Plain t/d -> dental t̪/d̪ while native tʃ stays tʃ (longest-match).
    assert g2p_espeak.map_espeak_pronunciation(
        "es", "d|e|ð̞|o|t|o|tʃ|e", lang="es", word="sample"
    ) == ("d\u032a", "e", "\u00f0", "o", "t\u032a", "o", "t\u0283", "e")
    # Tied affricate, lowered approximants β̞/ɣ̞, diphthongs, uvular χ -> x,
    # precomposed nasal ã -> decomposed ã matching spanish_mfa inventory.
    assert g2p_espeak.map_espeak_pronunciation(
        "es", "ˈt͡ʃ|aɪ|β̞|ɣ̞|χ|dʒ|rː|\u00e3", lang="es", word="sample2"
    ) == (
        "t\u0283",
        "a",
        "j",
        "\u03b2",
        "\u0263",
        "x",
        "\u025f\u029d",
        "r",
        "a\u0303",
    )


def test_korean_native_length_fortis_and_diphthongs() -> None:
    # Native long vowels/consonants and complex fortis/labialized phones are preserved.
    assert g2p_espeak.map_espeak_pronunciation(
        "ko", "eː|ʌː|mː|ɭː|tɕʰː|tɕ͈ʷ|p͈ʲ|dʑʷ", lang="ko", word="native"
    ) == (
        "e\u02d0",
        "\u028c\u02d0",
        "m\u02d0",
        "\u026d\u02d0",
        "t\u0255\u02b0\u02d0",
        "t\u0255\u0348\u02b7",
        "p\u0348\u02b2",
        "d\u0291\u02b7",
    )
    # eSpeak vowel/consonant equivalents: ɯ/ɯː -> ɨ/ɨː, ø -> w e, y -> w i,
    # ɯi -> ɰ i, tʃʰ -> tɕʰ, dʒ -> dʑ, fortis markers ʼ/'/ˀ -> ͈, fused chunks split cleanly.
    assert g2p_espeak.map_espeak_pronunciation(
        "ko", "kʼ|ɯː|t'|ø|pˀ|y|s'|ɯi|tʃʰ|dʒ|wʌː|kʰaː", lang="ko", word="equiv"
    ) == (
        "k\u0348",
        "\u0268\u02d0",
        "t\u0348",
        "w",
        "e",
        "p\u0348",
        "w",
        "i",
        "s\u0348",
        "\u0270",
        "i",
        "t\u0255\u02b0",
        "d\u0291",
        "w",
        "\u028c\u02d0",
        "k\u02b0",
        "\u0250",
    )


# ---------------------------------------------------------------------------
# Fallible output and boundary handling (never silently drop unknowns)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "raw_ipa", "expected_symbol"),
    [
        ("fr", "b|?|ʁ", "?"),
        ("fr", "b|θ|a", "\u03b8"),
        ("es", "m|ʁ|a", "\u0281"),
        ("ko", "ɡ|f|ɐ", "f"),
        # Unrecognized diacritic cluster must not silently drop the diacritic.
        ("es", "m|a\u0301|s", "a\u0301"),
        ("ko", "ɡ|m\u0348|ɐ", "m\u0348"),
        # Dangling/standalone tie bar or orphan length mark must fail.
        ("fr", "t\u0361", "t\u0361"),
        ("es", "\u0361", "\u0361"),
        ("ko", "\u02d0", "\u02d0"),
        # Language switch flags must fail clearly.
        ("ko", "(en)h|ə|l|oʊ(ko)", "(en)"),
    ],
)
def test_unknown_symbols_raise_value_error_with_context(
    family: str,
    raw_ipa: str,
    expected_symbol: str,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.map_espeak_pronunciation(
            family, raw_ipa, lang="tag_test", word="badword"
        )
    message = str(exc_info.value)
    assert "tag_test" in message
    assert "badword" in message
    assert expected_symbol in message


@pytest.mark.parametrize("raw_ipa", ["", "   ", "|||", "\u02c8", "\u02cc|\u02c8"])
def test_empty_or_stress_only_pronunciation_raises(raw_ipa: str) -> None:
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.map_espeak_pronunciation("fr", raw_ipa, lang="fr_tag", word="blank")
    message = str(exc_info.value)
    assert "fr_tag" in message
    assert "blank" in message


def test_predict_word_input_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bare str is rejected as TypeError.
    with pytest.raises(TypeError):
        g2p_espeak.predict("fr", "bonjour")

    # Empty word list validates lang/voice without touching the backend.
    def _should_not_load() -> Any:
        raise AssertionError("backend should not be loaded for empty word list")

    monkeypatch.setattr(g2p_espeak, "_load_espeak_dependencies", _should_not_load)
    assert g2p_espeak.predict("fr", []) == {}
    with pytest.raises(ValueError):
        g2p_espeak.predict("de", [])

    # Empty/whitespace/multiline words raise ValueError with tag and word.
    for bad_word in ("", "   ", "foo\nbar"):
        with pytest.raises(ValueError) as exc_info:
            g2p_espeak.predict("fr", [bad_word])
        assert "'fr'" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Mocked runtime: library/data setup, alias resolution, no global leakage
# ---------------------------------------------------------------------------


def test_predict_configures_and_restores_global_state_without_leakage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeEspeakWrapper.reset(
        initial_library="/prior/libespeak.so",
        initial_data_path="/prior/data",
    )
    monkeypatch.setenv("ESPEAK_DATA_PATH", "/prior/env-data")

    fake_backend_cls = _make_fake_backend_cls(
        supported={"fr-fr": "French", "es": "Spanish", "es-419": "LatAm", "ko": "Korean"},
        pronunciations={
            ("fr-fr", "bonjour"): "b|ɔ̃|ʒ|u|ʁ",
            ("es", "microplásticos"): "m|i|k|ɾ|o|p|l|a|s|t|i|k|o|s",
            ("es-419", "zapato"): "s|a|p|a|t|o",
            ("ko", "국물"): "ɡ|u|q|m|u|ɫ",
            ("ko", "bad"): "ɡ|?|ɐ",
        },
    )
    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            fake_backend_cls,
            _FakeEspeakWrapper,
            _FakeSeparator,
            "/bundled/libespeak-ng.dylib",
            "/bundled/espeak-ng-data",
        ),
    )

    fr_res = g2p_espeak.predict("fr", ["bonjour", "bonjour"])
    assert fr_res == {"bonjour": {("b", "\u0254\u0303", "\u0292", "u", "\u0281"): 1.0}}

    es_res = g2p_espeak.predict("es", ["microplásticos"])
    assert es_res == {
        "microplásticos": {
            (
                "m",
                "i",
                "k",
                "\u027e",
                "o",
                "p",
                "l",
                "a",
                "s",
                "t\u032a",
                "i",
                "k",
                "o",
                "s",
            ): 1.0
        }
    }

    # Alias es-la resolves to es-419, with arbitrary transcript alias tag.
    latam_res = g2p_espeak.predict("guest_latam", ["zapato"], voice="es-la")
    assert latam_res == {"zapato": {("s", "a", "p", "a", "t\u032a", "o"): 1.0}}

    ko_res = g2p_espeak.predict("ko", ["국물"])
    assert ko_res == {"국물": {("ɡ", "u", "k\u031a", "m", "u", "\u026d"): 1.0}}

    # Repeat call reuses cached backend without creating another or reconfiguring voice.
    g2p_espeak.predict("fr", ["bonjour"])
    assert [inst.language for inst in fake_backend_cls.instances] == [
        "fr-fr",
        "es",
        "es-419",
        "ko",
    ]
    assert all(inst.with_stress is False for inst in fake_backend_cls.instances)
    first_call_words, first_sep, first_strip = fake_backend_cls.instances[0].calls[0]
    assert first_call_words == ["bonjour"]
    assert (first_sep.phone, first_sep.word, first_sep.syllable) == ("|", " ", None)
    assert first_strip is True

    # Verify bundled library/data were active during backend calls.
    assert "/bundled/libespeak-ng.dylib" in fake_backend_cls.observed_libraries
    assert "/bundled/espeak-ng-data" in fake_backend_cls.observed_env_paths

    # Verify global state was restored after normal calls.
    assert os.environ.get("ESPEAK_DATA_PATH") == "/prior/env-data"
    assert _FakeEspeakWrapper._ESPEAK_LIBRARY == "/prior/libespeak.so"
    assert _FakeEspeakWrapper.data_path == "/prior/data"

    # Verify global state is also restored when mapping raises ValueError.
    with pytest.raises(ValueError):
        g2p_espeak.predict("ko", ["bad"])
    assert os.environ.get("ESPEAK_DATA_PATH") == "/prior/env-data"
    assert _FakeEspeakWrapper._ESPEAK_LIBRARY == "/prior/libespeak.so"
    assert _FakeEspeakWrapper.data_path == "/prior/data"


def test_predict_restores_unset_env_and_supports_data_parent_fallback_and_es_la(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeEspeakWrapper.reset(initial_library=None, initial_data_path=None)
    monkeypatch.delenv("ESPEAK_DATA_PATH", raising=False)

    # Simulate an older eSpeak NG build that expects parent of espeak-ng-data and
    # exposes legacy voice code 'es-la' instead of 'es-419'.
    fake_backend_cls = _make_fake_backend_cls(
        supported={"es-la": "Spanish (Latin America)"},
        pronunciations={("es-la", "zapato"): "s|a|p|a|t|o"},
        fail_data_paths={"/pkg/espeak-ng-data"},
    )
    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            fake_backend_cls,
            _FakeEspeakWrapper,
            _FakeSeparator,
            "/pkg/libespeak-ng.so",
            "/pkg/espeak-ng-data",
        ),
    )

    result = g2p_espeak.predict("es", ["zapato"], voice="es-419")
    assert result == {"zapato": {("s", "a", "p", "a", "t\u032a", "o"): 1.0}}
    assert fake_backend_cls.instances[0].language == "es-la"
    assert "ESPEAK_DATA_PATH" not in os.environ
    assert _FakeEspeakWrapper._ESPEAK_LIBRARY is None

    # Requesting a voice missing from installed eSpeak NG data raises ValueError.
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict("fr", ["bonjour"])
    assert "'fr'" in str(exc_info.value)
    assert "fr-fr" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Korean real-sentence segments (kh, ph, th, tʃh, q, tʃ, ɫ, ɯ) & Spanish eɪ
# ---------------------------------------------------------------------------


def test_korean_ascii_aspirated_digraphs_vs_separate_tokens() -> None:
    # Single-token ASCII-aspirated stops/affricates emitted by eSpeak NG ph_korean
    # map to single Korean MFA aspirated phones (never split into k+h / p+h).
    assert g2p_espeak.map_espeak_pronunciation(
        "ko", "kh|ʌ|ph|i", lang="ko", word="커피"
    ) == ("k\u02b0", "\u028c", "p\u02b0", "i")
    assert g2p_espeak.map_espeak_pronunciation(
        "ko", "ph|ɯ|ɾ|o|ɡ|ɯ|ɾ|ɛ|m", lang="ko", word="프로그램"
    ) == ("p\u02b0", "\u0268", "\u027e", "o", "\u0261", "\u0268", "\u027e", "\u025b", "m")
    assert g2p_espeak.map_espeak_pronunciation(
        "ko", "th|ɛ|q|s|i", lang="ko", word="택시"
    ) == ("t\u02b0", "\u025b", "k\u031a", "s", "i")
    assert g2p_espeak.map_espeak_pronunciation(
        "ko", "tʃh|i|n|ɡ|u|tʃ|i|ɡ|ɯ|m|ɫ", lang="ko", word="combo"
    ) == (
        "t\u0255\u02b0",
        "i",
        "n",
        "\u0261",
        "u",
        "t\u0255",
        "i",
        "\u0261",
        "\u0268",
        "m",
        "\u026d",
    )
    # Preserves native length and palatal/labial variants on ASCII-aspirated tokens.
    assert g2p_espeak.map_espeak_pronunciation(
        "ko", "khː|phː|thː|tʃhː|khʲ|khʷ|phʷ", lang="ko", word="variants"
    ) == (
        "k\u02b0\u02d0",
        "p\u02b0\u02d0",
        "t\u02b0\u02d0",
        "t\u0255\u02b0\u02d0",
        "c\u02b0",
        "k\u02b0",
        "w",
        "p\u02b0",
        "w",
    )
    # Separate pipe-delimited tokens stay distinct segments.
    assert g2p_espeak.map_espeak_pronunciation(
        "ko", "k|h|ɐ|p|h|ɐ|t|h|ɐ", lang="ko", word="separate"
    ) == ("k", "h", "\u0250", "p", "h", "\u0250", "t", "h", "\u0250")


def test_spanish_real_sentence_diphthong_ei_and_dental_stops() -> None:
    assert g2p_espeak.map_espeak_pronunciation(
        "es", "s|eɪ|s", lang="es", word="seis"
    ) == ("s", "e", "j", "s")
    assert g2p_espeak.map_espeak_pronunciation(
        "es", "b|eɪ|n|t|e", lang="es", word="veinte"
    ) == ("b", "e", "j", "n", "t\u032a", "e")
    assert g2p_espeak.map_espeak_pronunciation(
        "es", "d|a|t|o|s", lang="es", word="datos"
    ) == ("d\u032a", "a", "t\u032a", "o", "s")


# ---------------------------------------------------------------------------
# Span prediction: single backend call, grouping, and strict rejection
# ---------------------------------------------------------------------------


def test_predict_span_input_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(TypeError):
        g2p_espeak.predict_span("fr", "bonjour le monde")
    with pytest.raises(TypeError):
        g2p_espeak.predict_span("fr", b"bonjour")

    def _should_not_load() -> Any:
        raise AssertionError("backend should not be loaded for empty/invalid spans")

    monkeypatch.setattr(g2p_espeak, "_load_espeak_dependencies", _should_not_load)
    assert g2p_espeak.predict_span("fr", []) == []
    with pytest.raises(ValueError):
        g2p_espeak.predict_span("de", [])

    for bad_word in ("", "   ", "bon jour", "bon\tjour", "bon\njour", 123):
        with pytest.raises(ValueError) as exc_info:
            g2p_espeak.predict_span("fr", ["bonjour", bad_word])  # type: ignore[list-item]
        message = str(exc_info.value)
        assert "'fr'" in message
        assert "bonjour" in message
        assert repr(bad_word) in message


def test_predict_span_calls_phonemize_once_and_preserves_grouping_and_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeEspeakWrapper.reset(
        initial_library="/prior/libespeak.so",
        initial_data_path="/prior/data",
    )
    monkeypatch.setenv("ESPEAK_DATA_PATH", "/prior/env-data")

    fake_backend_cls = _make_fake_backend_cls(
        supported={"fr-fr": "French", "es": "Spanish", "es-419": "LatAm", "ko": "Korean"},
        pronunciations={
            # French full span + isolated words (note isolated "les" has no liaison /z/)
            # + proper prefixes and suffixes.
            ("fr-fr", "les amis et les chats"): "l|e|z a|m|i e l|e ʃ|a",
            ("fr-fr", "les"): "l|e",
            ("fr-fr", "amis"): "a|m|i",
            ("fr-fr", "et"): "e",
            ("fr-fr", "chats"): "ʃ|a",
            ("fr-fr", "les amis"): "l|e|z a|m|i",
            ("fr-fr", "les amis et"): "l|e|z a|m|i e",
            ("fr-fr", "les amis et les"): "l|e|z a|m|i e l|e",
            ("fr-fr", "amis et les chats"): "a|m|i e l|e ʃ|a",
            ("fr-fr", "et les chats"): "e l|e ʃ|a",
            ("fr-fr", "les chats"): "l|e ʃ|a",
            # Spanish full span + ownership probes.
            (
                "es",
                "seis datos veinte zapatos",
            ): "s|eɪ|s d|a|t|o|s b|eɪ|n|t|e θ|a|p|a|t|o|s",
            ("es", "seis"): "s|eɪ|s",
            ("es", "datos"): "d|a|t|o|s",
            ("es", "veinte"): "b|eɪ|n|t|e",
            ("es", "zapatos"): "θ|a|p|a|t|o|s",
            ("es", "seis datos"): "s|eɪ|s d|a|t|o|s",
            ("es", "seis datos veinte"): "s|eɪ|s d|a|t|o|s b|eɪ|n|t|e",
            ("es", "datos veinte zapatos"): "d|a|t|o|s b|eɪ|n|t|e θ|a|p|a|t|o|s",
            ("es", "veinte zapatos"): "b|eɪ|n|t|e θ|a|p|a|t|o|s",
            # LatAm Spanish 2-word span + isolated words.
            ("es-419", "seis zapatos"): "s|eɪ|s s|a|p|a|t|o|s",
            ("es-419", "seis"): "s|eɪ|s",
            ("es-419", "zapatos"): "s|a|p|a|t|o|s",
            # Korean full span + ownership probes.
            (
                "ko",
                "지금 커피 국물 프로그램",
            ): "tʃ|i|ɡ|ɯ|m kh|ʌ|ph|i ɡ|u|q|m|u|ɫ ph|ɯ|ɾ|o|ɡ|ɯ|ɾ|ɛ|m",
            ("ko", "지금"): "tʃ|i|ɡ|ɯ|m",
            ("ko", "커피"): "kh|ʌ|ph|i",
            ("ko", "국물"): "ɡ|u|q|m|u|ɫ",
            ("ko", "프로그램"): "ph|ɯ|ɾ|o|ɡ|ɯ|ɾ|ɛ|m",
            ("ko", "지금 커피"): "tʃ|i|ɡ|ɯ|m kh|ʌ|ph|i",
            ("ko", "지금 커피 국물"): "tʃ|i|ɡ|ɯ|m kh|ʌ|ph|i ɡ|u|q|m|u|ɫ",
            ("ko", "커피 국물 프로그램"): "kh|ʌ|ph|i ɡ|u|q|m|u|ɫ ph|ɯ|ɾ|o|ɡ|ɯ|ɾ|ɛ|m",
            ("ko", "국물 프로그램"): "ɡ|u|q|m|u|ɫ ph|ɯ|ɾ|o|ɡ|ɯ|ɾ|ɛ|m",
        },
    )
    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            fake_backend_cls,
            _FakeEspeakWrapper,
            _FakeSeparator,
            "/bundled/libespeak-ng.dylib",
            "/bundled/espeak-ng-data",
        ),
    )

    # French span: generator input, repeated word with context-dependent liaison.
    fr_words = ("les", "amis", "et", "les", "chats")
    fr_span = g2p_espeak.predict_span("fr", (w for w in fr_words))
    assert fr_span == [
        ("l", "e", "z"),
        ("a", "m", "i"),
        ("e",),
        ("l", "e"),
        ("\u0283", "a"),
    ]

    # Spanish span: eɪ -> e j and dental stops t̪, d̪.
    es_span = g2p_espeak.predict_span(
        "es", ["seis", "datos", "veinte", "zapatos"]
    )
    assert es_span == [
        ("s", "e", "j", "s"),
        ("d\u032a", "a", "t\u032a", "o", "s"),
        ("b", "e", "j", "n", "t\u032a", "e"),
        ("\u03b8", "a", "p", "a", "t\u032a", "o", "s"),
    ]

    # Alias tag + es-la voice override.
    latam_span = g2p_espeak.predict_span(
        "custom_latam", ["seis", "zapatos"], voice="es-la"
    )
    assert latam_span == [
        ("s", "e", "j", "s"),
        ("s", "a", "p", "a", "t\u032a", "o", "s"),
    ]

    # Korean span: kh, ph, q, tʃ, ɫ, ɯ mapped cleanly to korean_mfa phones.
    ko_span = g2p_espeak.predict_span(
        "ko", ["지금", "커피", "국물", "프로그램"]
    )
    assert ko_span == [
        ("t\u0255", "i", "\u0261", "\u0268", "m"),
        ("k\u02b0", "\u028c", "p\u02b0", "i"),
        ("\u0261", "u", "k\u031a", "m", "u", "\u026d"),
        ("p\u02b0", "\u0268", "\u027e", "o", "\u0261", "\u0268", "\u027e", "\u025b", "m"),
    ]

    # Each bounded span invoked phonemize(...) ONCE with full sentence first
    # plus deduplicated isolated words, proper prefixes, and proper suffixes.
    assert [inst.language for inst in fake_backend_cls.instances] == [
        "fr-fr",
        "es",
        "es-419",
        "ko",
    ]
    expected_batches = [
        [
            "les amis et les chats",
            "les",
            "amis",
            "et",
            "chats",
            "les amis",
            "les amis et",
            "les amis et les",
            "amis et les chats",
            "et les chats",
            "les chats",
        ],
        [
            "seis datos veinte zapatos",
            "seis",
            "datos",
            "veinte",
            "zapatos",
            "seis datos",
            "seis datos veinte",
            "datos veinte zapatos",
            "veinte zapatos",
        ],
        [
            "seis zapatos",
            "seis",
            "zapatos",
        ],
        [
            "지금 커피 국물 프로그램",
            "지금",
            "커피",
            "국물",
            "프로그램",
            "지금 커피",
            "지금 커피 국물",
            "커피 국물 프로그램",
            "국물 프로그램",
        ],
    ]
    for inst, expected_batch in zip(fake_backend_cls.instances, expected_batches):
        assert len(inst.calls) == 1
        call_texts, call_sep, call_strip = inst.calls[0]
        assert call_texts == expected_batch
        assert (call_sep.phone, call_sep.word, call_sep.syllable) == ("|", " ", None)
        assert call_strip is True

    # Verify set_data_path was invoked with str(data_path) and state restored.
    assert "/bundled/espeak-ng-data" in _FakeEspeakWrapper.data_path_calls
    assert os.environ.get("ESPEAK_DATA_PATH") == "/prior/env-data"
    assert _FakeEspeakWrapper._ESPEAK_LIBRARY == "/prior/libespeak.so"
    assert _FakeEspeakWrapper.data_path == "/prior/data"


@pytest.mark.parametrize(
    ("words", "raw_span", "expected_fragments"),
    [
        # Too many groups (e.g. hyphenated word split into two groups) -> no guessing.
        (["bonjour", "peut-être"], "b|ɔ̃|ʒ|u|ʁ p|ø t|ɛ|t|ʁ", ["expected 2", "got 3"]),
        # Too few groups.
        (["bonjour", "le", "monde"], "b|ɔ̃|ʒ|u|ʁ m|ɔ̃|d", ["expected 3", "got 2"]),
        # Empty / whitespace-only output.
        (["bonjour", "monde"], "", ["no pronunciation"]),
        (["bonjour", "monde"], "   ", ["no pronunciation"]),
        # Consecutive/leading/trailing word separators -> empty groups rejected.
        (["bonjour", "monde"], "b|ɔ̃|ʒ|u|ʁ  m|ɔ̃|d", ["expected 2", "got 3"]),
        (["bonjour", "monde"], " b|ɔ̃|ʒ|u|ʁ m|ɔ̃|d", ["expected 2", "got 3"]),
        (["bonjour", "monde"], "b|ɔ̃|ʒ|u|ʁ m|ɔ̃|d ", ["expected 2", "got 3"]),
        (["un", "deux", "trois"], "b|ɔ̃|ʒ|u|ʁ  ", ["malformed word group", "'deux'"]),
        # Unexpected interior tab or multi-line span output.
        (["bonjour"], "b|ɔ̃|ʒ|u|ʁ\tm|ɔ̃|d", ["malformed word group", "'bonjour'"]),
        (["bonjour", "monde"], "b|ɔ̃|ʒ|u|ʁ\nm|ɔ̃|d", ["multi-line"]),
        # Empty/stress-only phone group.
        (["bonjour", "monde"], "b|ɔ̃|ʒ|u|ʁ |||", ["'monde'", "no mappable phones"]),
        (["bonjour", "monde"], "b|ɔ̃|ʒ|u|ʁ \u02c8", ["'monde'", "no mappable phones"]),
        # Unknown phone or language switch inside one span word.
        (["bonjour", "monde"], "b|ɔ̃|ʒ|u|ʁ m|?|d", ["'monde'", "'?'"]),
        (["bonjour", "monde"], "b|ɔ̃|ʒ|u|ʁ (en)w|ɜ|l|d(fr)", ["'monde'", "'(en)'"]),
    ],
)
def test_predict_span_rejects_mismatched_and_malformed_outputs(
    monkeypatch: pytest.MonkeyPatch,
    words: list[str],
    raw_span: str,
    expected_fragments: list[str],
) -> None:
    _FakeEspeakWrapper.reset(
        initial_library="/prior/libespeak.so",
        initial_data_path="/prior/data",
    )
    monkeypatch.setenv("ESPEAK_DATA_PATH", "/prior/env-data")

    joined = " ".join(words)
    pronunciations = {
        ("fr-fr", "bonjour"): "b|ɔ̃|ʒ|u|ʁ",
        ("fr-fr", "peut-être"): "p|ø t|ɛ|t|ʁ",
        ("fr-fr", "le"): "l|ə",
        ("fr-fr", "monde"): "m|ɔ̃|d",
        ("fr-fr", "un"): "ɛ̃",
        ("fr-fr", "deux"): "d|ø",
        ("fr-fr", "trois"): "t|ʁ|w|a",
        ("fr-fr", "bonjour le"): "b|ɔ̃|ʒ|u|ʁ l|ə",
        ("fr-fr", "le monde"): "l|ə m|ɔ̃|d",
        ("fr-fr", "un deux"): "ɛ̃ d|ø",
        ("fr-fr", "deux trois"): "d|ø t|ʁ|w|a",
    }
    pronunciations[("fr-fr", joined)] = raw_span
    fake_backend_cls = _make_fake_backend_cls(
        supported={"fr-fr": "French"},
        pronunciations=pronunciations,
    )
    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            fake_backend_cls,
            _FakeEspeakWrapper,
            _FakeSeparator,
            "/bundled/libespeak-ng.dylib",
            "/bundled/espeak-ng-data",
        ),
    )

    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict_span("fr_tag", words, voice="fr-fr")
    message = str(exc_info.value)
    assert "'fr_tag'" in message
    assert repr(words) in message
    for fragment in expected_fragments:
        assert fragment in message

    assert os.environ.get("ESPEAK_DATA_PATH") == "/prior/env-data"
    assert _FakeEspeakWrapper._ESPEAK_LIBRARY == "/prior/libespeak.so"
    assert _FakeEspeakWrapper.data_path == "/prior/data"


@pytest.mark.parametrize(
    ("words", "pronunciations", "expected_fragments"),
    [
        # Actual compensated regression: "parce que" merges (2 -> 1) while "123"
        # expands (1 -> 2), yielding 3 groups for 3 words.
        (
            ["parce", "que", "123"],
            {
                ("fr-fr", "parce que 123"): "p|a|ʁ|s|k|ə s|ɑ̃ v|ɛ̃|t|t|ʁ|w|a",
                ("fr-fr", "parce"): "p|a|ʁ|s",
                ("fr-fr", "que"): "k|ə",
                ("fr-fr", "123"): "s|ɑ̃ v|ɛ̃|t|t|ʁ|w|a",
                ("fr-fr", "parce que"): "p|a|ʁ|s|k|ə",
                ("fr-fr", "que 123"): "k|ə s|ɑ̃ v|ɛ̃|t|t|ʁ|w|a",
            },
            ["ownership check failed", "on word ['123']", "expected 1", "got 2"],
        ),
        # Purely contextual offsetting merge + expansion where every isolated word
        # yields 1 group: caught by proper prefix group count.
        (
            ["parce", "que", "dix"],
            {
                ("fr-fr", "parce que dix"): "p|a|ʁ|s|k|ə d|i s|i",
                ("fr-fr", "parce"): "p|a|ʁ|s",
                ("fr-fr", "que"): "k|ə",
                ("fr-fr", "dix"): "d|i|s",
                ("fr-fr", "parce que"): "p|a|ʁ|s|k|ə",
                ("fr-fr", "que dix"): "k|ə d|i|s",
            },
            [
                "ownership check failed",
                "on prefix ['parce', 'que']",
                "expected 2",
                "got 1",
            ],
        ),
        # Reverse-direction contextual expansion + merge where isolated words and
        # proper prefixes match cardinality: caught by proper suffix group count.
        (
            ["dix", "parce", "que"],
            {
                ("fr-fr", "dix parce que"): "d|i s|i p|a|ʁ|s|k|ə",
                ("fr-fr", "dix"): "d|i|s",
                ("fr-fr", "parce"): "p|a|ʁ|s",
                ("fr-fr", "que"): "k|ə",
                ("fr-fr", "dix parce"): "d|i|s p|a|ʁ|s",
                ("fr-fr", "parce que"): "p|a|ʁ|s|k|ə",
            },
            [
                "ownership check failed",
                "on suffix ['parce', 'que']",
                "expected 2",
                "got 1",
            ],
        ),
        # Silent deleted token offsetting a multi-group token -> equal cardinality,
        # caught by isolated word validation.
        (
            ["bonjour", "...", "123"],
            {
                ("fr-fr", "bonjour ... 123"): "b|ɔ̃|ʒ|u|ʁ s|ɑ̃ v|ɛ̃|t|t|ʁ|w|a",
                ("fr-fr", "bonjour"): "b|ɔ̃|ʒ|u|ʁ",
                ("fr-fr", "..."): "",
                ("fr-fr", "123"): "s|ɑ̃ v|ɛ̃|t|t|ʁ|w|a",
                ("fr-fr", "bonjour ..."): "b|ɔ̃|ʒ|u|ʁ",
                ("fr-fr", "... 123"): "s|ɑ̃ v|ɛ̃|t|t|ʁ|w|a",
            },
            ["ownership check failed", "on word ['...']", "no pronunciation"],
        ),
        # Stress-only isolated token offsetting a contextual expansion.
        (
            ["bonjour", "x", "dix"],
            {
                ("fr-fr", "bonjour x dix"): "b|ɔ̃|ʒ|u|ʁ d|i s|i",
                ("fr-fr", "bonjour"): "b|ɔ̃|ʒ|u|ʁ",
                ("fr-fr", "x"): "\u02c8",
                ("fr-fr", "dix"): "d|i|s",
                ("fr-fr", "bonjour x"): "b|ɔ̃|ʒ|u|ʁ \u02c8",
                ("fr-fr", "x dix"): "\u02c8 d|i|s",
            },
            ["ownership check failed", "on word ['x']", "no mappable phones"],
        ),
    ],
)
def test_predict_span_rejects_compensated_merge_and_expansion(
    monkeypatch: pytest.MonkeyPatch,
    words: list[str],
    pronunciations: dict[tuple[str, str], str],
    expected_fragments: list[str],
) -> None:
    _FakeEspeakWrapper.reset()
    fake_backend_cls = _make_fake_backend_cls(
        supported={"fr-fr": "French"},
        pronunciations=pronunciations,
    )
    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            fake_backend_cls,
            _FakeEspeakWrapper,
            _FakeSeparator,
            "/bundled/libespeak-ng.dylib",
            "/bundled/espeak-ng-data",
        ),
    )

    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict_span("fr", words)
    message = str(exc_info.value)
    assert "'fr'" in message
    assert repr(words) in message
    for fragment in expected_fragments:
        assert fragment in message
    assert len(fake_backend_cls.instances) == 1
    assert len(fake_backend_cls.instances[0].calls) == 1


def test_predict_span_allows_single_group_digits_and_consecutive_contextual_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeEspeakWrapper.reset()
    fake_backend_cls = _make_fake_backend_cls(
        supported={"fr-fr": "French", "es": "Spanish"},
        pronunciations={
            # Single-group digit token must remain valid (no blanket digit rejection).
            ("fr-fr", "bonjour 5 chats"): "b|ɔ̃|ʒ|u|ʁ s|ɛ̃|k ʃ|a",
            ("fr-fr", "bonjour"): "b|ɔ̃|ʒ|u|ʁ",
            ("fr-fr", "5"): "s|ɛ̃|k",
            ("fr-fr", "chats"): "ʃ|a",
            ("fr-fr", "bonjour 5"): "b|ɔ̃|ʒ|u|ʁ s|ɛ̃|k",
            ("fr-fr", "5 chats"): "s|ɛ̃|k ʃ|a",
            # Consecutive Spanish spirantization (b/d/g -> β/ð/ɣ) differs from
            # isolated forms on 4 adjacent words while preserving 1:1 ownership.
            (
                "es",
                "la boca de goma bonita",
            ): "l|a β|o|k|a ð|e ɣ|o|m|a β|o|n|i|t|a",
            ("es", "la"): "l|a",
            ("es", "boca"): "b|o|k|a",
            ("es", "de"): "d|e",
            ("es", "goma"): "ɡ|o|m|a",
            ("es", "bonita"): "b|o|n|i|t|a",
            ("es", "la boca"): "l|a β|o|k|a",
            ("es", "la boca de"): "l|a β|o|k|a ð|e",
            ("es", "la boca de goma"): "l|a β|o|k|a ð|e ɣ|o|m|a",
            ("es", "boca de goma bonita"): "b|o|k|a ð|e ɣ|o|m|a β|o|n|i|t|a",
            ("es", "de goma bonita"): "d|e ɣ|o|m|a β|o|n|i|t|a",
            ("es", "goma bonita"): "ɡ|o|m|a β|o|n|i|t|a",
        },
    )
    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            fake_backend_cls,
            _FakeEspeakWrapper,
            _FakeSeparator,
            "/bundled/libespeak-ng.dylib",
            "/bundled/espeak-ng-data",
        ),
    )

    fr_digits = g2p_espeak.predict_span("fr", ["bonjour", "5", "chats"])
    assert fr_digits == [
        ("b", "\u0254\u0303", "\u0292", "u", "\u0281"),
        ("s", "\u025b\u0303", "k"),
        ("\u0283", "a"),
    ]

    es_lenited = g2p_espeak.predict_span("es", ["la", "boca", "de", "goma", "bonita"])
    assert es_lenited == [
        ("l", "a"),
        ("\u03b2", "o", "k", "a"),
        ("\u00f0", "e"),
        ("\u0263", "o", "m", "a"),
        ("\u03b2", "o", "n", "i", "t\u032a", "a"),
    ]
    assert all(len(inst.calls) == 1 for inst in fake_backend_cls.instances)


def test_predict_span_long_span_uses_bounded_computation_and_validates_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _make_callable_backend(resolver: Any) -> Any:
        class _CallableBackend:
            calls: list[list[str]] = []

            @classmethod
            def supported_languages(cls) -> dict[str, str]:
                return {"fr-fr": "French"}

            def __init__(self, language: str, *, with_stress: bool = False) -> None:
                self.language = language

            def phonemize(
                self,
                texts: list[str],
                *,
                separator: _FakeSeparator,
                strip: bool = False,
            ) -> list[str]:
                self.__class__.calls.append(list(texts))
                return [resolver(text) for text in texts]

        return _CallableBackend

    def _install(backend_cls: Any) -> None:
        _FakeEspeakWrapper.reset()
        monkeypatch.setattr(
            g2p_espeak,
            "_load_espeak_dependencies",
            lambda: (
                backend_cls,
                _FakeEspeakWrapper,
                _FakeSeparator,
                "/bundled/libespeak-ng.dylib",
                "/bundled/espeak-ng-data",
            ),
        )

    n = g2p_espeak._MAX_FULL_PREFIX_SPAN + 12
    cycle_prons = ("b|ɔ̃|ʒ|u|ʁ", "m|ɔ̃|d", "ʃ|a", "n|ɔ|t|ʁ")
    base_words = [f"mot{i}" for i in range(n)]
    base_map = {f"mot{i}": cycle_prons[i % 4] for i in range(n)}

    # 1. Valid long span with localized contextual liaison: succeeds in bounded O(n)
    #    tokens while preserving full-sentence contextual phones.
    valid_words = list(base_words)
    valid_words[5:7] = ["les", "amis"]
    valid_words[25:27] = ["les", "amis"]

    def _liaison_resolver(text: str) -> str:
        toks = text.split()
        out: list[str] = []
        for idx, tok in enumerate(toks):
            if tok == "les" and idx + 1 < len(toks) and toks[idx + 1] == "amis":
                out.append("l|e|z")
            elif tok == "les":
                out.append("l|e")
            elif tok == "amis":
                out.append("a|m|i")
            else:
                out.append(base_map[tok])
        return " ".join(out)

    valid_backend = _make_callable_backend(_liaison_resolver)
    _install(valid_backend)
    valid_out = g2p_espeak.predict_span("fr", valid_words)
    assert len(valid_out) == n
    assert valid_out[5] == ("l", "e", "z")
    assert valid_out[6] == ("a", "m", "i")
    assert valid_out[25] == ("l", "e", "z")
    assert valid_out[26] == ("a", "m", "i")
    total_tokens = sum(
        len(text.split()) for batch in valid_backend.calls for text in batch
    )
    # Full O(n^2) prefixes+suffixes for n=44 would send >1800 tokens; linear path stays bounded.
    assert total_tokens < 6 * n

    # 2. Long span with compensated 2-word merge + contextual expansion: caught in pass 1.
    pair_comp_words = list(base_words)
    pair_comp_words[2:4] = ["parce", "que"]
    pair_comp_words[-1] = "dix"
    pair_comp_full = " ".join(pair_comp_words)
    extra_map = {**base_map, "parce": "p|a|ʁ|s", "que": "k|ə", "dix": "d|i|s"}

    def _pair_comp_resolver(text: str) -> str:
        if text == pair_comp_full:
            toks = text.split()
            out = [extra_map[tok] for tok in toks]
            out[2:4] = ["p|a|ʁ|s|k|ə"]
            out[-1:] = ["d|i", "s|i"]
            return " ".join(out)
        if text == "parce que":
            return "p|a|ʁ|s|k|ə"
        return " ".join(extra_map[tok] for tok in text.split())

    _install(_make_callable_backend(_pair_comp_resolver))
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict_span("fr", pair_comp_words)
    assert "on pair ['parce', 'que']" in str(exc_info.value)

    # 3. Long span with 3-word contextual merge + local expansion where all 1-grams
    #    and 2-grams pass: caught by local anchored window validation.
    tri_words = list(base_words)
    tri_words[10:14] = ["a0", "a1", "a2", "dix"]
    tri_full = " ".join(tri_words)
    tri_map = {**extra_map, "a0": "a", "a1": "e", "a2": "i"}

    def _tri_comp_resolver(text: str) -> str:
        toks = text.split()
        out = [tri_map[tok] for tok in toks]
        if text == tri_full:
            out[10:14] = ["a|e", "i", "d|i", "s|i"]
            return " ".join(out)
        for idx in range(len(toks) - 2):
            if toks[idx : idx + 3] == ["a0", "a1", "a2"]:
                out[idx : idx + 3] = ["a|e", "i"]
                break
        return " ".join(out)

    _install(_make_callable_backend(_tri_comp_resolver))
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict_span("fr", tri_words)
    assert "window" in str(exc_info.value)

    # 4. Long span with an uncorroborated contiguous context-changed run exceeding
    #    the anchored window limit must be rejected explicitly.
    unanchored_full = " ".join(base_words)
    change_end = 5 + g2p_espeak._MAX_ANCHORED_WINDOW

    def _unanchored_resolver(text: str) -> str:
        toks = text.split()
        out = [base_map[tok] for tok in toks]
        if text == unanchored_full:
            for idx in range(5, change_end + 1):
                out[idx] = "l|e|z"
        return " ".join(out)

    _install(_make_callable_backend(_unanchored_resolver))
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict_span("fr", base_words)
    assert "local context corroboration" in str(exc_info.value)
    assert "mot5" in str(exc_info.value)

    # 5. Shift masked behind repeated identical isolated pronunciations expands the
    #    boundary anchor past the repeat block and rejects explicitly.
    repeat_words = ["a0", "a1"] + ["et"] * (n - 3) + ["dix"]
    repeat_full = " ".join(repeat_words)
    repeat_map = {"a0": "a", "a1": "i", "et": "e", "dix": "d|i|s"}

    def _repeat_shift_resolver(text: str) -> str:
        if text == repeat_full:
            return " ".join(["a|i", "e"] + ["e"] * (n - 3) + ["d|i|s"])
        return " ".join(repeat_map[tok] for tok in text.split())

    _install(_make_callable_backend(_repeat_shift_resolver))
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict_span("fr", repeat_words)
    assert "local context corroboration" in str(exc_info.value)
    assert "a0" in str(exc_info.value)

    # 6. Oversized (>16) context-changed window corroborated by immediate local
    #    context succeeds in bounded linear tokens; a 3-word merge inside one fails.
    changed_slice = set(base_words[1 : change_end + 1])

    def _corroborated_oversized_resolver(text: str) -> str:
        toks = text.split()
        return " ".join(
            "l|e|z" if idx > 0 and tok in changed_slice else base_map[tok]
            for idx, tok in enumerate(toks)
        )

    oversized_backend = _make_callable_backend(_corroborated_oversized_resolver)
    _install(oversized_backend)
    oversized_out = g2p_espeak.predict_span("fr", base_words)
    assert len(oversized_out) == n
    assert oversized_out[0] == tuple(base_map[base_words[0]].split("|"))
    assert all(
        oversized_out[idx] == ("l", "e", "z") for idx in range(1, change_end + 1)
    )
    oversized_tokens = sum(
        len(text.split()) for batch in oversized_backend.calls for text in batch
    )
    assert oversized_tokens < 7 * n

    def _oversized_tri_merge_resolver(text: str) -> str:
        toks = text.split()
        out = [
            "l|e|z" if idx > 0 and tok in changed_slice else base_map[tok]
            for idx, tok in enumerate(toks)
        ]
        if text == unanchored_full:
            out[8:11] = ["l|e|z", "l|e"]
            out[15:16] = ["l|e", "z"]
            return " ".join(out)
        for idx in range(len(toks) - 2):
            if toks[idx : idx + 3] == base_words[8:11]:
                out[idx : idx + 3] = ["l|e|z", "l|e"]
                break
        return " ".join(out)

    _install(_make_callable_backend(_oversized_tri_merge_resolver))
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict_span("fr", base_words)
    assert "window triplet" in str(exc_info.value)


def test_predict_span_oversized_changed_window_spanish_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spanish_words = (
        "la banda de Diego grababa diversos discos de boleros de diferentes "
        "décadas de buena gana durante varios días de verano en el estudio "
        "del barrio donde habían grabado también los mejores artistas de la "
        "ciudad"
    ).split()
    assert len(spanish_words) == 35
    assert len(spanish_words) > g2p_espeak._MAX_FULL_PREFIX_SPAN

    try:
        g2p_espeak._load_espeak_dependencies()
    except (ImportError, RuntimeError, OSError) as exc:
        pytest.skip(f"eSpeak NG unavailable: {exc}")

    prons = g2p_espeak.predict_span("es", spanish_words)
    assert len(prons) == len(spanish_words)
    assert all(isinstance(phones, tuple) and phones for phones in prons)
    assert prons[1] == g2p_espeak.predict_span("es", ["la", "banda", "de"])[1]
    assert prons[1] != g2p_espeak.predict_span("es", ["banda"])[0]

    real_phonemize = g2p_espeak._phonemize_with_espeak

    def _corrupted_full_span(
        spec: Any,
        texts: list[str],
        *args: Any,
        **kwargs: Any,
    ) -> list[str]:
        outputs = list(real_phonemize(spec, texts, *args, **kwargs))
        for idx, text in enumerate(texts):
            if len(text.split()) == len(spanish_words):
                parts = [
                    part
                    for part in outputs[idx].split(g2p_espeak._WORD_SEPARATOR)
                    if part
                ]
                assert len(parts) == len(spanish_words)
                parts[5], parts[6] = parts[6], parts[5]
                outputs[idx] = g2p_espeak._WORD_SEPARATOR.join(parts)
        return outputs

    monkeypatch.setattr(g2p_espeak, "_phonemize_with_espeak", _corrupted_full_span)
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict_span("es", spanish_words)
    assert "local context corroboration" in str(exc_info.value)
    assert "diversos" in str(exc_info.value)


@pytest.mark.parametrize("bad_return", ["b|ɔ̃|ʒ|u|ʁ m|ɔ̃|d", [], ["a", "b"]])
def test_predict_span_rejects_backend_protocol_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    bad_return: Any,
) -> None:
    _FakeEspeakWrapper.reset()

    class _BadReturnBackend:
        @classmethod
        def supported_languages(cls) -> dict[str, str]:
            return {"fr-fr": "French"}

        def __init__(self, language: str, *, with_stress: bool = False) -> None:
            self.language = language

        def phonemize(
            self,
            words: list[str],
            *,
            separator: _FakeSeparator,
            strip: bool = False,
        ) -> Any:
            return bad_return

    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            _BadReturnBackend,
            _FakeEspeakWrapper,
            _FakeSeparator,
            "/bundled/libespeak-ng.dylib",
            "/bundled/espeak-ng-data",
        ),
    )

    with pytest.raises(RuntimeError) as exc_info:
        g2p_espeak.predict_span("fr", ["bonjour", "monde"])
    message = str(exc_info.value)
    assert "'fr'" in message
    assert "['bonjour', 'monde']" in message


# ---------------------------------------------------------------------------
# Guard against old phonemizer without EspeakWrapper.set_data_path
# ---------------------------------------------------------------------------


def test_old_phonemizer_without_set_data_path_never_invokes_espeak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ESPEAK_DATA_PATH", "/prior/env-data")

    class _OldWrapperWithoutSetDataPath:
        _ESPEAK_LIBRARY: Any = "/prior/libespeak.so"
        library_calls: list[Any] = []

        @classmethod
        def set_library(cls, library: Any) -> None:
            cls.library_calls.append(library)
            cls._ESPEAK_LIBRARY = library

    class _NeverCallBackend:
        @classmethod
        def supported_languages(cls) -> dict[str, str]:
            raise AssertionError("supported_languages must not be called without set_data_path")

        def __init__(self, language: str, *, with_stress: bool = False) -> None:
            raise AssertionError("EspeakBackend must not be instantiated without set_data_path")

    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            _NeverCallBackend,
            _OldWrapperWithoutSetDataPath,
            _FakeSeparator,
            "/bundled/libespeak-ng.dylib",
            "/bundled/espeak-ng-data",
        ),
    )

    for call in (
        lambda: g2p_espeak.predict("fr", ["bonjour"]),
        lambda: g2p_espeak.predict_span("fr", ["bonjour", "monde"]),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            call()
        message = str(exc_info.value)
        assert "set_data_path" in message
        assert "phontab" in message

    assert _OldWrapperWithoutSetDataPath.library_calls == []
    assert _OldWrapperWithoutSetDataPath._ESPEAK_LIBRARY == "/prior/libespeak.so"
    assert os.environ.get("ESPEAK_DATA_PATH") == "/prior/env-data"


def test_bundled_library_without_data_path_or_set_library_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeEspeakWrapper.reset(initial_library="/prior/libespeak.so")

    class _NeverCallBackend:
        @classmethod
        def supported_languages(cls) -> dict[str, str]:
            raise AssertionError("supported_languages must not be called")

    # Missing data_path alongside bundled lib_path must fail before set_library.
    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            _NeverCallBackend,
            _FakeEspeakWrapper,
            _FakeSeparator,
            "/bundled/libespeak-ng.dylib",
            None,
        ),
    )
    with pytest.raises(RuntimeError) as exc_info:
        g2p_espeak.predict_span("fr", ["bonjour"])
    assert "phontab" in str(exc_info.value)
    assert _FakeEspeakWrapper.library_calls == []

    # Wrapper missing set_library must fail before touching backend.
    class _WrapperMissingSetLibrary:
        @classmethod
        def set_data_path(cls, data_path: Any) -> None:
            raise AssertionError("set_data_path must not be called without set_library")

    monkeypatch.setattr(
        g2p_espeak,
        "_load_espeak_dependencies",
        lambda: (
            _NeverCallBackend,
            _WrapperMissingSetLibrary,
            _FakeSeparator,
            "/bundled/libespeak-ng.dylib",
            "/bundled/espeak-ng-data",
        ),
    )
    with pytest.raises(RuntimeError) as exc_info:
        g2p_espeak.predict("fr", ["bonjour"])
    assert "set_library" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Live integration tests (executed when phonemizer + espeakng-loader are installed)
# ---------------------------------------------------------------------------


def _require_live_espeak() -> None:
    pytest.importorskip("phonemizer")
    pytest.importorskip("espeakng_loader")


def test_live_espeak_fr_es_ko_same_install() -> None:
    _require_live_espeak()
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    prev_env = os.environ.get("ESPEAK_DATA_PATH")
    prev_lib = getattr(EspeakWrapper, "_ESPEAK_LIBRARY", None)

    fr_words = ["bonjour", "microplastique", "parfum", "peut-être"]
    fr_out = g2p_espeak.predict("fr", fr_words)
    assert set(fr_out) == set(fr_words)
    for word, prons in fr_out.items():
        assert len(prons) == 1
        (phones, prob), = prons.items()
        assert prob == 1.0
        assert len(phones) > 0
        assert set(phones).issubset(g2p_espeak.MODEL_PHONES["fr"]), (word, phones)
    assert next(iter(fr_out["bonjour"])) == (
        "b",
        "\u0254\u0303",
        "\u0292",
        "u",
        "\u0281",
    )

    es_words = ["microplásticos", "zapato", "niño", "perro", "noche"]
    es_spain = g2p_espeak.predict("es", es_words)
    es_latam = g2p_espeak.predict("custom_latam", es_words, voice="es-419")
    es_latam_alias = g2p_espeak.predict("es", ["zapato"], voice="es-la")

    for result in (es_spain, es_latam, es_latam_alias):
        for word, prons in result.items():
            (phones, prob), = prons.items()
            assert prob == 1.0
            assert len(phones) > 0
            assert set(phones).issubset(g2p_espeak.MODEL_PHONES["es"]), (word, phones)

    micro_phones = next(iter(es_spain["microplásticos"]))
    assert "t\u032a" in micro_phones
    assert "t" not in micro_phones
    assert next(iter(es_spain["zapato"]))[0] == "\u03b8"
    assert next(iter(es_latam["zapato"]))[0] == "s"
    assert es_latam_alias["zapato"] == es_latam["zapato"]

    ko_words = ["감사합니다", "서사", "국물", "옷이"]
    ko_out = g2p_espeak.predict("ko", ko_words)
    assert set(ko_out) == set(ko_words)
    for word, prons in ko_out.items():
        (phones, prob), = prons.items()
        assert prob == 1.0
        assert len(phones) > 0
        assert set(phones).issubset(g2p_espeak.MODEL_PHONES["ko"]), (word, phones)

    gukmul_phones = next(iter(ko_out["국물"]))
    assert "q" not in gukmul_phones
    assert "\u026b" not in gukmul_phones

    # Verify live calls did not leak global environment or wrapper state.
    assert os.environ.get("ESPEAK_DATA_PATH") == prev_env
    assert getattr(EspeakWrapper, "_ESPEAK_LIBRARY", None) == prev_lib


def test_live_espeak_wrapper_capabilities_and_predict_span() -> None:
    _require_live_espeak()
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    assert callable(getattr(EspeakWrapper, "set_library", None))
    assert callable(getattr(EspeakWrapper, "set_data_path", None))

    data_path = Path(str(espeakng_loader.get_data_path()))
    assert (data_path / "phontab").is_file() or (
        data_path / "espeak-ng-data" / "phontab"
    ).is_file()

    prev_env = os.environ.get("ESPEAK_DATA_PATH")
    prev_lib = getattr(EspeakWrapper, "_ESPEAK_LIBRARY", None)
    prev_data = getattr(EspeakWrapper, "data_path", None)

    fr_span = ["bonjour", "notre", "parfum", "reste", "magnifique"]
    fr_out = g2p_espeak.predict_span("fr", fr_span)
    assert len(fr_out) == len(fr_span)
    for word, phones in zip(fr_span, fr_out):
        assert len(phones) > 0
        assert set(phones).issubset(g2p_espeak.MODEL_PHONES["fr"]), (word, phones)
        assert not ({"<eps>", "sil", "spn"} & set(phones))
    assert fr_out[0] == ("b", "\u0254\u0303", "\u0292", "u", "\u0281")

    es_span = ["seis", "niños", "tienen", "datos", "veinte", "zapatos"]
    es_spain = g2p_espeak.predict_span("es", es_span)
    es_latam = g2p_espeak.predict_span("custom_latam", es_span, voice="es-419")
    es_latam_alias = g2p_espeak.predict_span("es", es_span, voice="es-la")

    for result in (es_spain, es_latam, es_latam_alias):
        assert len(result) == len(es_span)
        for word, phones in zip(es_span, result):
            assert len(phones) > 0
            assert set(phones).issubset(g2p_espeak.MODEL_PHONES["es"]), (word, phones)
            assert not ({"<eps>", "sil", "spn"} & set(phones))
            assert "t" not in phones
            assert "d" not in phones
            assert "e\u026a" not in phones
        # seis / veinte diphthong eɪ mapped to e j, and dental stops mapped to t̪.
        assert ("e", "j") in zip(result[0], result[0][1:])
        assert "t\u032a" in result[2]
        assert ("e", "j") in zip(result[4], result[4][1:])
        assert "t\u032a" in result[4]
        assert "t\u032a" in result[5]

    assert es_spain[5][0] == "\u03b8"
    assert es_latam[5][0] == "s"
    assert es_latam_alias == es_latam

    ko_span = ["지금", "커피", "국물", "감사합니다"]
    ko_out = g2p_espeak.predict_span("ko", ko_span)
    assert len(ko_out) == len(ko_span)
    for word, phones in zip(ko_span, ko_out):
        assert len(phones) > 0
        assert set(phones).issubset(g2p_espeak.MODEL_PHONES["ko"]), (word, phones)
        assert not ({"<eps>", "sil", "spn"} & set(phones))

    assert "t\u0255" in ko_out[0]
    assert "\u0268" in ko_out[0]
    assert "t\u0283" not in ko_out[0]
    assert "\u026f" not in ko_out[0]
    assert "k\u02b0" in ko_out[1]
    assert "p\u02b0" in ko_out[1]
    assert "h" not in ko_out[1]
    assert "k\u031a" in ko_out[2]
    assert "\u026d" in ko_out[2]
    assert "q" not in ko_out[2]
    assert "\u026b" not in ko_out[2]

    # Live mismatched word group count must be rejected without guessing.
    with pytest.raises(ValueError) as exc_info:
        g2p_espeak.predict_span("fr", ["bonjour", "...", "monde"])
    mismatch_msg = str(exc_info.value)
    assert "'fr'" in mismatch_msg
    assert "bonjour" in mismatch_msg
    assert "monde" in mismatch_msg

    # Live compensated regression: "parce que" merges while "123" expands -> 3 groups
    # for 3 words, which must be rejected instead of silently shifting ownership.
    with pytest.raises(ValueError) as comp_exc_info:
        g2p_espeak.predict_span("fr", ["parce", "que", "123"])
    comp_msg = str(comp_exc_info.value)
    assert "'fr'" in comp_msg
    assert "['parce', 'que', '123']" in comp_msg

    # Single-group numeric tokens remain accepted (no blanket digit rejection).
    fr_digit_out = g2p_espeak.predict_span("fr", ["bonjour", "3"])
    assert len(fr_digit_out) == 2
    for phones in fr_digit_out:
        assert len(phones) > 0
        assert set(phones).issubset(g2p_espeak.MODEL_PHONES["fr"])

    # Verify live calls did not leak global environment or wrapper state.
    assert os.environ.get("ESPEAK_DATA_PATH") == prev_env
    assert getattr(EspeakWrapper, "_ESPEAK_LIBRARY", None) == prev_lib
    assert getattr(EspeakWrapper, "data_path", None) == prev_data
