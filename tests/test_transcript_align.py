from contextlib import contextmanager
import json
from pathlib import Path
import pytest

from kaldi_rust import transcript_align

REF = {"text": "hello world", "source": "same"}


def _row(uid="u1", **kw):
    return {
        "utterance_id": uid,
        "audio": "a.wav",
        "language": "en",
        "reference": REF,
        **kw,
    }


def _write(root, name, rows):
    path = root / name
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf8",
    )
    return path


def _patch(monkeypatch, *, fail_word=None):
    state = {"sessions": 0, "calls": [], "g2p": None}
    monkeypatch.setattr(transcript_align, "use_cli_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(
        transcript_align,
        "resolve_resources",
        lambda w, m, d, g2p_config=None: (
            {x["lang"]: Path(f"{x['lang']}.zip") for x in w},
            {},
        ),
    )

    @contextmanager
    def session(vocab, models, dicts, *, generate_oovs=None, g2p_engine=None):
        state["sessions"] += 1
        state["g2p"] = g2p_engine

        def align(audio, words, *, score_candidates=True):
            state["calls"].append((audio, words, score_candidates))
            if fail_word and any(w["word"] == fail_word for w in words):
                raise RuntimeError("boom")
            return {
                "duration": 0.5 * len(words),
                "words": [
                    {
                        "word": w["word"],
                        "lang": w["lang"],
                        "start": i * 0.5,
                        "end": (i + 1) * 0.5,
                        "phones": [
                            {
                                "phone": w["word"].upper(),
                                "start": i * 0.5,
                                "end": (i + 1) * 0.5,
                            }
                        ],
                    }
                    for i, w in enumerate(words)
                ],
            }

        yield align

    monkeypatch.setattr(transcript_align, "alignment_session", session)
    return state


def test_paired_and_single_separate_calls(tmp_path, monkeypatch):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    paired_m = _write(
        tmp_path,
        "p.jsonl",
        [
            _row(
                "spk.01 utt 1",
                hypothesis={"text": "[ko] 안녕 [en] world", "source": "same"},
            ),
            {
                "utterance_id": "hyp_only",
                "audio": "a.wav",
                "hypothesis": {"text": "[en] hi", "source": "asr"},
            },
        ],
    )
    state = _patch(monkeypatch)
    transcript_align.main(
        [str(paired_m), str(tmp_path / "op"), "--g2p-engine", "en=mfa,ko=g2pk2"]
    )
    assert (
        state["sessions"] == 1
        and state["g2p"].is_external("ko")
        and not state["g2p"].is_external("en")
    )
    assert len(state["calls"]) == 3 and all(
        a == audio and sc is False for a, _, sc in state["calls"]
    )
    assert [c[1] for c in state["calls"][:2]] == [
        [{"word": "hello", "lang": "en"}, {"word": "world", "lang": "en"}],
        [{"word": "안녕", "lang": "ko"}, {"word": "world", "lang": "en"}],
    ]
    paired = json.loads(
        (tmp_path / "op" / "spk.01 utt 1.json").read_text(encoding="utf8")
    )
    ref_out, hyp_out = (
        paired["alignments"]["reference"],
        paired["alignments"]["hypothesis"],
    )
    assert (
        paired["utterance_id"] == "spk.01 utt 1"
        and paired["audio"] == str(audio)
        and set(paired["alignments"]) == {"reference", "hypothesis"}
    )
    assert (
        ref_out["source"] == hyp_out["source"] == "same"
        and hyp_out["text"] == "[ko] 안녕 [en] world"
    )
    assert ref_out["words"][0]["phones"][0]["phone"] == "HELLO"
    transcript_align.main(
        [str(_write(tmp_path, "s.jsonl", [_row("spk.01 utt 1")])), str(tmp_path / "os")]
    )
    assert (
        json.loads((tmp_path / "os" / "spk.01 utt 1.json").read_text(encoding="utf8"))[
            "alignments"
        ]["reference"]
        == ref_out
    )


def test_atomic_pair_failure_and_aliases(tmp_path, monkeypatch):
    out_dir, audio = tmp_path / "out", tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    state = _patch(monkeypatch, fail_word="boom")
    manifest = _write(
        tmp_path, "m.jsonl", [_row(hypothesis={"text": "boom", "source": "asr"})]
    )
    assert (
        pytest.raises(
            SystemExit, transcript_align.main, [str(manifest), str(out_dir)]
        ).value.code
        == 1
    )
    assert len(state["calls"]) == 2 and not (out_dir / "u1.json").exists()
    out_dir.mkdir()
    (out_dir / "sym.json").symlink_to(audio)
    alias_m = _write(out_dir, "u1.json", [_row()])
    for path in (
        alias_m,
        _write(tmp_path, "c.jsonl", [_row("u1"), _row("u2", audio="out/u1.json")]),
        _write(tmp_path, "s.jsonl", [_row("sym")]),
    ):
        assert (
            pytest.raises(
                SystemExit, transcript_align.main, [str(path), str(out_dir)]
            ).value.code
            == 1
        )
    assert "u1" in alias_m.read_text(encoding="utf8")


@pytest.mark.parametrize(
    "rows",
    [
        [{"utterance_id": "u1", "audio": "a.wav"}],
        [_row(reference={"text": "hi", "source": " "})],
        [_row(hypthesis={"text": "misspelled role", "source": "asr"})],
        [_row("../bad")],
        [_row("a/b")],
        [_row("..")],
        [_row("Utt1"), _row("utt1")],
        [_row("caf\u00e9"), _row("cafe\u0301")],
        [{"utterance_id": "u1", "audio": "a.wav", "reference": REF}],
        [_row(language=None, reference={"text": "[en] hi", "source": "s"})],
        [_row(language="", reference={"text": "[en] hi", "source": "s"})],
    ],
)
def test_rejects_invalid_manifests(tmp_path, monkeypatch, rows):
    out_dir, state = tmp_path / "out", _patch(monkeypatch)
    assert (
        pytest.raises(
            SystemExit,
            transcript_align.main,
            [str(_write(tmp_path, "m.jsonl", rows)), str(out_dir)],
        ).value.code
        == 1
    )
    assert state["sessions"] == 0 and not out_dir.exists()
