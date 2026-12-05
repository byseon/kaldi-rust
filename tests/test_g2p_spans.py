"""Unit and optional real-backend tests for span-level Korean and Epitran G2P."""

from __future__ import annotations

import pathlib
import sys
import unittest
from unittest import mock

try:
    from kaldi_rust import g2p_epitran, g2p_korean
except ModuleNotFoundError:
    _PYTHON_SRC = pathlib.Path(__file__).resolve().parents[1] / "python"
    if _PYTHON_SRC.is_dir():
        sys.path.insert(0, str(_PYTHON_SRC))
    from kaldi_rust import g2p_epitran, g2p_korean


class _SpyG2p:
    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.calls: list[str] = []

    def __call__(self, text: str) -> str:
        self.calls.append(text)
        return self._responses[text]


class _SpyEpitran:
    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.calls: list[str] = []

    def transliterate(self, text: str) -> str:
        self.calls.append(text)
        return self._responses[text]


class _TransListOnlyEpitran:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def trans_list(self, text: str) -> list[str]:
        self.calls.append(text)
        return list(text.replace(" ", ""))


class TestKoreanG2pSpan(unittest.TestCase):
    def test_predict_span_calls_once_preserves_duplicates_and_context(self) -> None:
        words = ["신발을", "신고", "신고", "했다"]
        sentence = "신발을 신고 신고 했다"
        spy = _SpyG2p({sentence: "신바를 신꼬 신고 핻따"})

        with mock.patch.object(g2p_korean, "_get_g2p", return_value=spy):
            result = g2p_korean.predict_span("ko", words)

        self.assertEqual(spy.calls, [sentence])
        self.assertEqual(
            result,
            [
                ("\u0255\u02b0", "i", "n", "b", "\u0250", "\u027e", "\u0268", "\u026d"),
                ("\u0255\u02b0", "i", "n", "k\u0348", "o"),
                ("\u0255\u02b0", "i", "n", "\u0261", "o"),
                ("\u0266", "\u025b", "t\u031a", "t\u0348", "\u0250"),
            ],
        )
        self.assertNotEqual(result[1], result[2])
        for phones in result:
            self.assertTrue(set(phones) <= g2p_korean.KOREAN_MFA_PHONES)

    def test_predict_span_ambiguous_word_boundaries_error_without_rerun(self) -> None:
        cases = [
            (["할", "수", "있어요"], "할쑤 이써요"),
            (["1개", "주세요"], "한 개 주세요"),
            (["한국어", "?", "발음"], "한구거  바름"),
        ]
        for words, output in cases:
            sentence = " ".join(words)
            spy = _SpyG2p({sentence: output})
            with self.subTest(words=words, output=output):
                with mock.patch.object(g2p_korean, "_get_g2p", return_value=spy):
                    with self.assertRaises(ValueError) as ctx:
                        g2p_korean.predict_span("ko-KR", words)
                self.assertEqual(spy.calls, [sentence])
                message = str(ctx.exception)
                self.assertIn("ko-KR", message)
                self.assertIn(sentence, message)

    def test_predict_span_rejects_whitespace_inside_token(self) -> None:
        spy = _SpyG2p({})
        with mock.patch.object(g2p_korean, "_get_g2p", return_value=spy):
            with self.assertRaises(ValueError) as ctx:
                g2p_korean.predict_span("ko", ["학교 앞", "에"])
        self.assertEqual(spy.calls, [])
        self.assertIn("ko", str(ctx.exception))
        self.assertIn("학교 앞", str(ctx.exception))

    def test_predict_backwards_compatibility(self) -> None:
        spy = _SpyG2p({"국물": "궁물"})
        with mock.patch.object(g2p_korean, "_get_g2p", return_value=spy):
            result = g2p_korean.predict("ko", ["국물", "국물"])
        self.assertEqual(spy.calls, ["국물"])
        self.assertEqual(
            result,
            {"국물": {("k", "u", "\u014b", "m", "u", "\u026d"): 1.0}},
        )

    def test_predict_span_cross_word_phonology_and_duplicates(self) -> None:
        cases = [
            (
                ["집", "안"],
                "집 안",
                [
                    ("t\u0255", "i"),
                    ("b", "\u0250", "n"),
                ],
            ),
            (
                ["집", "안", "집", "안"],
                "집 안 집 안",
                [
                    ("t\u0255", "i"),
                    ("b", "\u0250", "n"),
                    ("d\u0291", "i"),
                    ("b", "\u0250", "n"),
                ],
            ),
            (
                ["올", "리가"],
                "올 리가",
                [
                    ("o", "\u028e"),
                    ("\u028e", "i", "\u0261", "\u0250"),
                ],
            ),
            (
                ["올", "라디오"],
                "올 라디오",
                [
                    ("o", "\u026d"),
                    ("\u026d", "\u0250", "d", "i", "o"),
                ],
            ),
            (
                ["국", "물", "국", "물"],
                "국 물 국 물",
                [
                    ("k", "u", "\u014b"),
                    ("m", "u", "\u026d"),
                    ("\u0261", "u", "\u014b"),
                    ("m", "u", "\u026d"),
                ],
            ),
        ]
        for words, spoken, expected in cases:
            sentence = " ".join(words)
            spy = _SpyG2p({sentence: spoken})
            with self.subTest(words=words, spoken=spoken):
                with mock.patch.object(g2p_korean, "_get_g2p", return_value=spy):
                    result = g2p_korean.predict_span("ko", words)
                self.assertEqual(spy.calls, [sentence])
                self.assertEqual(len(result), len(words))
                self.assertEqual(result, expected)
                for phones in result:
                    self.assertTrue(phones)
                    self.assertTrue(set(phones) <= g2p_korean.KOREAN_MFA_PHONES)

    def test_predict_span_resets_at_breaks_and_preserves_single_word_predict(
        self,
    ) -> None:
        spy = _SpyG2p({"집": "집", "안": "안", "올": "올", "리가": "리가"})
        with mock.patch.object(g2p_korean, "_get_g2p", return_value=spy):
            self.assertEqual(
                g2p_korean.predict_span("ko", ["집"]),
                [("t\u0255", "i", "p\u031a")],
            )
            self.assertEqual(
                g2p_korean.predict_span("ko", ["안"]),
                [("\u0250", "n")],
            )
            self.assertEqual(
                g2p_korean.predict_span("ko", ["올"]),
                [("o", "\u026d")],
            )
            self.assertEqual(
                g2p_korean.predict_span("ko", ["리가"]),
                [("\u027e\u02b2", "i", "\u0261", "\u0250")],
            )
            self.assertEqual(
                g2p_korean.predict("ko", ["집", "안"]),
                {
                    "집": {("t\u0255", "i", "p\u031a"): 1.0},
                    "안": {("\u0250", "n"): 1.0},
                },
            )
        self.assertEqual(
            g2p_korean.hangul_to_phones("집 안"),
            ("t\u0255", "i", "p\u031a", "\u0250", "n"),
        )

    def test_predict_span_real_g2pk2(self) -> None:
        try:
            g2p_korean._get_g2p(g2p_korean.DEFAULT_VOICE)
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f"g2pk2 unavailable: {exc}")

        result = g2p_korean.predict_span("ko", ["국물", "한국어", "국물"])
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0], ("k", "u", "\u014b", "m", "u", "\u026d"))
        self.assertEqual(
            result[1],
            ("\u0266", "\u0250", "n", "\u0261", "u", "\u0261", "\u028c"),
        )
        self.assertEqual(result[2], ("\u0261", "u", "\u014b", "m", "u", "\u026d"))
        self.assertNotEqual(result[0], result[2])

        for words, expected in (
            (["집", "안"], [("t\u0255", "i"), ("b", "\u0250", "n")]),
            (["올", "리가"], [("o", "\u028e"), ("\u028e", "i", "\u0261", "\u0250")]),
        ):
            span_result = g2p_korean.predict_span("ko", words)
            self.assertEqual(span_result, expected)
            for phones in span_result:
                self.assertTrue(set(phones) <= g2p_korean.KOREAN_MFA_PHONES)

        for phones in result:
            self.assertTrue(set(phones) <= g2p_korean.KOREAN_MFA_PHONES)


class TestEpitranG2pSpan(unittest.TestCase):
    def test_predict_span_calls_once_preserves_duplicates_and_context(self) -> None:
        words = ["rosa", "chico", "rosa"]
        sentence = "rosa chico rosa"
        spy = _SpyEpitran({sentence: "rosa t\u0283iko \u027eosa"})

        with mock.patch.object(g2p_epitran, "_get_epitran", return_value=spy):
            result = g2p_epitran.predict_span("es", words)

        self.assertEqual(spy.calls, [sentence])
        self.assertEqual(
            result,
            [
                ("r", "o", "s", "a"),
                ("t\u0283", "i", "k", "o"),
                ("\u027e", "o", "s", "a"),
            ],
        )
        self.assertNotEqual(result[0], result[2])
        for phones in result:
            self.assertTrue(set(phones) <= g2p_epitran.SPANISH_MFA_PHONES)

    def test_predict_span_ambiguous_word_boundaries_error_without_rerun(self) -> None:
        cases = [
            (["el", "gato", "negro"], "el\u0261ato ne\u0261\u027eo"),
            (["el", "gato"], "el \u0261a to"),
            (["el", "h", "gato"], "el  \u0261ato"),
        ]
        for words, ipa in cases:
            sentence = " ".join(words)
            spy = _SpyEpitran({sentence: ipa})
            with self.subTest(words=words, ipa=ipa):
                with mock.patch.object(g2p_epitran, "_get_epitran", return_value=spy):
                    with self.assertRaises(ValueError) as ctx:
                        g2p_epitran.predict_span("es-MX", words)
                self.assertEqual(spy.calls, [sentence])
                message = str(ctx.exception)
                self.assertIn("es-MX", message)
                self.assertIn(sentence, message)

    def test_predict_span_requires_transliterate_api(self) -> None:
        backend = _TransListOnlyEpitran()
        with mock.patch.object(g2p_epitran, "_get_epitran", return_value=backend):
            with self.assertRaises(RuntimeError) as ctx:
                g2p_epitran.predict_span("es", ["el", "gato"])
        self.assertEqual(backend.calls, [])
        self.assertIn("es", str(ctx.exception))
        self.assertIn("el gato", str(ctx.exception))

    def test_predict_span_rejects_whitespace_inside_token(self) -> None:
        spy = _SpyEpitran({})
        with mock.patch.object(g2p_epitran, "_get_epitran", return_value=spy):
            with self.assertRaises(ValueError) as ctx:
                g2p_epitran.predict_span("es", ["el gato", "negro"])
        self.assertEqual(spy.calls, [])
        self.assertIn("es", str(ctx.exception))
        self.assertIn("el gato", str(ctx.exception))

    def test_predict_backwards_compatibility(self) -> None:
        spy = _SpyEpitran({"chico": "t\u0283iko"})
        with mock.patch.object(g2p_epitran, "_get_epitran", return_value=spy):
            result = g2p_epitran.predict("es", ["chico", "chico"])
        self.assertEqual(spy.calls, ["chico"])
        self.assertEqual(
            result,
            {"chico": {("t\u0283", "i", "k", "o"): 1.0}},
        )

    def test_predict_span_real_epitran_preserves_separators(self) -> None:
        try:
            epi = g2p_epitran._get_epitran(g2p_epitran.SUPPORTED_VOICE)
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f"epitran unavailable: {exc}")

        raw_ipa = epi.transliterate("chico mucho chico")
        groups = raw_ipa.split(" ")
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(groups))

        result = g2p_epitran.predict_span("es", ["chico", "mucho", "chico"])
        self.assertEqual(
            result,
            [
                ("t\u0283", "i", "k", "o"),
                ("m", "u", "t\u0283", "o"),
                ("t\u0283", "i", "k", "o"),
            ],
        )
        for phones in result:
            self.assertTrue(set(phones) <= g2p_epitran.SPANISH_MFA_PHONES)


if __name__ == "__main__":
    unittest.main()
