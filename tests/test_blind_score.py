from contextlib import contextmanager
import json
import sys
import zipfile
from pathlib import Path
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "egs" / "gop_speechocean762")
)
import blind_score


def _write_jsonl(path: Path, rows: list[dict | str]) -> Path:
    path.write_text(
        "\n".join(
            r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in rows
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_strict_blindness_stream_and_protection(tmp_path: Path):
    bad_rows = [
        {
            "utterance_id": "u1",
            "audio": "a.wav",
            "text": "cat",
            "language": "en",
            "observed_phones": ["K"],
        },
        {"utterance_id": "u1", "audio": "a.wav", "text": "cat"},
        {"utterance_id": "u1", "audio": "a.wav", "text": "", "language": "en"},
        '{"utterance_id": "u1", "utterance_id": "u2", "audio": "a.wav", "text": "cat", "language": "en"}',
        '{"utterance_id": "u1", "audio": "a.wav"',
    ]
    for i, bad in enumerate(bad_rows):
        with pytest.raises(ValueError):
            blind_score.read_prompts(_write_jsonl(tmp_path / f"bad{i}.jsonl", [bad]))
    dup = _write_jsonl(
        tmp_path / "dup.jsonl",
        [
            {"utterance_id": "u1", "audio": "a.wav", "text": "cat", "language": "en"},
            {"utterance_id": "u1", "audio": "b.wav", "text": "cat", "language": "en"},
        ],
    )
    with pytest.raises(ValueError, match="duplicate utterance_id"):
        blind_score.read_prompts(dup)
    p = _write_jsonl(
        tmp_path / "ok.jsonl",
        [{"utterance_id": "u1", "audio": "a.wav", "text": "cat", "language": "en"}],
    )
    before = p.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="protected"):
        blind_score.score_prompts(p, p, {}, {})
    assert p.read_text(encoding="utf-8") == before
    for bad_g2p in (["g2pk2"], ["ko=mfa"]):
        with pytest.raises(ValueError):
            blind_score.parse_explicit_g2p_engines(bad_g2p)


def test_phone_error_score_sign_finite_and_null():
    good = blind_score._phone_error_score(
        {
            "phone": "K",
            "frame_count": 10,
            "candidates": [{"phones": ["K"], "forward_log_score": -10.0}],
        }
    )
    poor = blind_score._phone_error_score(
        {
            "phone": "K",
            "frame_count": 10,
            "candidates": [{"phones": ["K"], "forward_log_score": -50.0}],
        }
    )
    assert good == pytest.approx(1.0) and poor == pytest.approx(5.0) and poor > good
    assert (
        blind_score._phone_error_score(
            {
                "phone": "K",
                "frame_count": 10,
                "candidates": [{"phones": ["K_B"], "forward_log_score": 0.0}],
            }
        )
        == 0.0
    )
    for bad in (
        {"phone": "K", "frame_count": 10, "candidates": []},
        {
            "phone": "K",
            "frame_count": 0,
            "candidates": [{"phones": ["K"], "forward_log_score": -10.0}],
        },
        {
            "phone": "K",
            "frame_count": 10,
            "candidates": [{"phones": ["K"], "forward_log_score": float("nan")}],
        },
        {
            "phone": "K",
            "frame_count": 10,
            "candidates": [{"phones": ["K"], "forward_log_score": float("inf")}],
        },
        {
            "phone": "K",
            "frame_count": 10,
            "candidates": [{"phones": ["K", "AE"], "forward_log_score": -10.0}],
        },
    ):
        assert blind_score._phone_error_score(bad) is None


def test_dict_vs_external_oov_reuse_and_failures(tmp_path: Path, monkeypatch):
    for name in ("en.zip", "ko.zip", "e1.wav", "e2.wav", "e3.wav", "k1.wav"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "en.dict").write_text(
        "the\tDH AH0\nthe\tDH IY0\ncat\tK AE T\n", encoding="utf-8"
    )
    (tmp_path / "ko.dict").write_text(
        "학교\th a k̚ k͈ j o\n학교\th a k̚ k j o\n", encoding="utf-8"
    )
    prompts = _write_jsonl(
        tmp_path / "prompts.jsonl",
        [
            {
                "utterance_id": "en1",
                "audio": "e1.wav",
                "text": "THE CAT",
                "language": "en",
            },
            {
                "utterance_id": "en2",
                "audio": "e2.wav",
                "text": "THE ZZZOOV",
                "language": "en",
            },
            {"utterance_id": "en3", "audio": "e3.wav", "text": "CAT", "language": "en"},
            {
                "utterance_id": "ko1",
                "audio": "k1.wav",
                "text": "학교 챗지피티",
                "language": "ko",
            },
            {
                "utterance_id": "ko2",
                "audio": "missing.wav",
                "text": "학교",
                "language": "ko",
            },
        ],
    )
    sessions, seen_tokens = [], {}

    @contextmanager
    def fake_session(words, models, dicts, *, generate_oovs=None, g2p_engines=None):
        assert generate_oovs is None
        sessions.append((sorted(models), dict(g2p_engines or {})))

        def _align(audio, tokens, *, score_candidates=False):
            assert score_candidates is True
            seen_tokens[Path(audio).name] = tokens
            if Path(audio).name == "e3.wav":
                raise RuntimeError("align boom")
            return {
                "words": [
                    {
                        "word": t["word"],
                        "lang": t["lang"],
                        "phones": [
                            {
                                "phone": "P1",
                                "frame_count": 4,
                                "candidates": [
                                    {"phones": ["P1"], "forward_log_score": -12.0}
                                ],
                            },
                            {"phone": "spn", "frame_count": 2, "candidates": []},
                        ],
                    }
                    for t in tokens
                ]
            }

        yield _align

    monkeypatch.setattr(blind_score, "alignment_session", fake_session)
    out = tmp_path / "scores.jsonl"
    argv = [
        str(prompts),
        str(out),
        "--model",
        f"en={tmp_path / 'en.zip'}",
        "--dict",
        f"en={tmp_path / 'en.dict'}",
        "--model",
        f"ko={tmp_path / 'ko.zip'}",
        "--dict",
        f"ko={tmp_path / 'ko.dict'}",
        "--g2p-engine",
        "ko=g2pk2",
    ]
    assert blind_score.main(argv) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["utterance_id"] for r in rows] == ["en1", "en2", "en3", "ko1", "ko2"]
    assert sessions == [(["en"], {}), (["ko"], {"ko": "g2pk2"})]
    assert seen_tokens["e1.wav"][0]["pronunciations"] == ["DH AH0"]
    assert seen_tokens["k1.wav"] == [
        {"word": "학교", "lang": "ko", "pronunciations": ["h a k̚ k͈ j o"]},
        {"word": "챗지피티", "lang": "ko"},
    ]
    assert rows[0]["error"] is None and rows[0]["words"][0]["phones"] == [
        {"error_score": 3.0, "phone": "P1"},
        {"error_score": None, "phone": "spn"},
    ]
    assert [(r["words"], r["error"]) for r in (rows[1], rows[2], rows[4])] == [
        ([], "oov"),
        ([], "alignment_error"),
        ([], "missing_audio"),
    ]
    assert rows[3]["error"] is None and len(rows[3]["words"]) == 2


def _write_mfa_zip(path: Path, meta: dict | str, member: str = "meta.json") -> Path:
    body = meta if isinstance(meta, str) else json.dumps(meta, ensure_ascii=False)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(member, body)
    return path


@pytest.mark.parametrize(("other", "margin"), [(-44, -1.0), (-40, 0.0), (-32, 2.0)])
def test_margin_signed_per_frame(other, margin):
    candidates = [("AA0", -40), ("AA1", -10), ("EH0", other), ("T", other)]
    phone = {"phone": "AA0_B", "frame_count": 4, "candidates": [
        {"phones": [p], "forward_log_score": score} for p, score in candidates
    ]}
    assert blind_score._phone_margin_score(phone, "en-US") == {
        "target_nll": 10.0, "error_score": margin, "best_alternative_phone": "EH0"
    }
    phone["candidates"] = phone["candidates"][:2]
    assert blind_score._phone_margin_score(phone, "en-US") == {
        "target_nll": 10.0, "error_score": None, "best_alternative_phone": None
    }
    phone["candidates"][0]["forward_log_score"] = float("nan")
    assert all(v is None for v in blind_score._phone_margin_score(phone, "en-US").values())


def test_mfa_inventory_validation_and_english_stress(tmp_path: Path):
    en_zip = _write_mfa_zip(
        tmp_path / "en.zip",
        {
            "phones": ["T", "AA1", "AA0", "AA1", "AE1", "sil", "spn", "UNK"],
            "oov_phone": "UNK",
            "optional_silence_phone": "sil",
        },
    )
    phones = blind_score._read_mfa_phones(en_zip)
    assert phones == ["AA0", "AA1", "AE1", "T"]
    nested = _write_mfa_zip(
        tmp_path / "nested.zip", {"phones": ["b", "a"]}, member="model/meta.json"
    )
    assert blind_score._read_mfa_phones(nested) == ["a", "b"]

    for tag in ("en", "en-US", "en_GB", "EN"):
        assert blind_score._build_phone_alternatives(phones, tag) == {
            "AA0": ["AE1", "T"],
            "AA1": ["AE1", "T"],
            "AE1": ["AA0", "AA1", "T"],
            "T": ["AA0", "AA1", "AE1"],
        }
    for tag in ("ko", "zh"):
        assert blind_score._build_phone_alternatives(phones, tag) == {
            "AA0": ["AA1", "AE1", "T"],
            "AA1": ["AA0", "AE1", "T"],
            "AE1": ["AA0", "AA1", "T"],
            "T": ["AA0", "AA1", "AE1"],
        }
    assert blind_score._build_phone_alternatives(["AA0", "AA1", "AA2"], "en") == {
        "AA0": [],
        "AA1": [],
        "AA2": [],
    }

    raw = tmp_path / "raw.zip"
    raw.write_bytes(b"not-a-zip")
    with pytest.raises(ValueError):
        blind_score._read_mfa_phones(raw)
    nometa = tmp_path / "nometa.zip"
    with zipfile.ZipFile(nometa, "w"):
        pass
    with pytest.raises(ValueError):
        blind_score._read_mfa_phones(nometa)
    with pytest.raises(ValueError):
        blind_score._read_mfa_phones(_write_mfa_zip(tmp_path / "badjson.zip", "{bad"))
    for i, bad_meta in enumerate(
        (
            {},
            {"phones": []},
            {"phones": "K"},
            {"phones": ["sil", "spn"]},
            {"phones": ["K", ""]},
            {"phones": ["K", "K T"]},
            {"phones": ["K", "K_B"]},
            {"phones": ["K", 1]},
        )
    ):
        with pytest.raises(ValueError):
            blind_score._read_mfa_phones(
                _write_mfa_zip(tmp_path / f"bad_{i}.zip", bad_meta)
            )


def test_alternatives_follow_language_for_dictionary_and_g2p_tokens():
    inventories = {"en": {"T": ["D"]}, "ko": {"t": ["tʰ"]}}
    words = [{"word": "tea", "lang": "en"}, {"word": "티", "lang": "ko"}]
    tokens = blind_score._build_tokens(words, {"en": {"tea": "T IY1"}}, {"ko": "g2pk2"}, inventories)
    assert tokens[0]["phone_alternatives"] == inventories["en"]
    assert tokens[1]["phone_alternatives"] == inventories["ko"]
    assert "pronunciations" not in tokens[1]
