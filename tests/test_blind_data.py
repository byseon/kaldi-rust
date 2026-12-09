import csv
import json
import sys
import zipfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "egs" / "gop_speechocean762")
)
import blind_data


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _make_ko_group(
    base: Path,
    name: str,
    rows: list[tuple],
    *,
    stale: bool = False,
    ext: bool = False,
    alt: bool = False,
    cols: tuple[str, ...] = ("pair", "key", "case", "score", "gender", "l1"),
    npz: tuple[str, ...] = ("key", "utterance", "wav"),
) -> tuple[Path, Path]:
    zpath, pdir, edir = base / f"{name}.zip", base / name, base / f"{name}_ext"
    for d in (pdir / "wavs", edir):
        d.mkdir(parents=True, exist_ok=True)
    recs = []
    with zipfile.ZipFile(zpath, "w") as zf:
        for pid, uid, spk, prompt, wi, pi, case in rows:
            zf.writestr(
                f"{uid}.json",
                json.dumps(
                    {
                        "file_info": {
                            "fileName": f"{uid}.wav",
                            "speakerID": spk,
                            "gender": "F" if alt else "M",
                        },
                        "transcription": {
                            "Reading": prompt,
                            "ReadingLabelText": "다른 문장" if alt else prompt,
                        },
                    },
                    ensure_ascii=False,
                ),
            )
            tgt = (edir if ext else pdir / "wavs") / f"sha_{uid}.wav"
            tgt.write_bytes(b"RIFF")
            recs.append(
                {
                    "pair": pid,
                    "key": f"{uid}:{wi}:{pi}",
                    "utterance": uid,
                    "wav": f"/old/wavs/{tgt.name}" if stale else str(tgt),
                    "case": str(case),
                    "score": "9.9" if alt else "0.1",
                    "gender": "F" if alt else "M",
                    "l1": "ja" if alt else "zh",
                }
            )
    np.savez(pdir / "test.npz", **{k: np.array([r[k] for r in recs]) for k in npz})
    with open(pdir / "probe.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    return zpath, pdir


def test_english_adapter_and_overlap(tmp_path: Path) -> None:
    corpus = tmp_path / "speechocean762"
    for d in ("WAVE", "train", "test", "resource"):
        (corpus / d).mkdir(parents=True)
    for name in ("u1a.WAV", "u1b.WAV", "u2a.WAV"):
        (corpus / "WAVE" / name).write_bytes(b"RIFF")
    for split, rows in (
        (
            "train",
            [
                ("u1b", "WAVE/u1b.WAV", "HELLO", "s1"),
                ("u1a", "WAVE/u1a.WAV", "HI", "s1"),
            ],
        ),
        ("test", [("u2a", "WAVE/u2a.WAV", "BEAR", "s2")]),
    ):
        for fn, idx in (("wav.scp", 1), ("text", 2), ("utt2spk", 3)):
            (corpus / split / fn).write_text(
                "\n".join(f"{r[0]} {r[idx]}" for r in rows) + "\n", encoding="utf-8"
            )
    (corpus / "resource" / "scores.json").write_text(
        json.dumps(
            {
                "u1a": {
                    "words": [
                        {
                            "text": "HI",
                            "phones": ["HH", "AY1"],
                            "phones-accuracy": [2.0, 2],
                        }
                    ]
                },
                "u1b": {
                    "words": [
                        {"text": "HELLO", "phones": ["HH"], "phones-accuracy": [0.5]}
                    ]
                },
                "u2a": {
                    "words": [
                        {
                            "text": "BEAR",
                            "phones": ["B", "EH1", "R"],
                            "phones-accuracy": [2.0, 1.5, 0],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out_en"
    assert blind_data.main(["english", str(corpus), str(out)]) == 0
    dp, dg, tp, tg = (
        _read_jsonl(out / n)
        for n in (
            "dev.prompts.jsonl",
            "dev.gold.jsonl",
            "test.prompts.jsonl",
            "test.gold.jsonl",
        )
    )
    assert [r["utterance_id"] for r in dp] == ["u1a"] and [
        r["utterance_id"] for r in tp
    ] == ["u2a"]
    assert all(
        set(r) == {"utterance_id", "audio", "text", "language"}
        and r["language"] == "en"
        and Path(r["audio"]).is_file()
        for r in dp + tp
    )
    assert (
        dp[0]["text"] == "HI"
        and [p["error"] for p in dg[0]["words"][0]["phones"]] == [False, False]
        and [p["error"] for p in tg[0]["words"][0]["phones"]] == [False, True, True]
    )
    (corpus / "test" / "utt2spk").write_text("u2a s1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        blind_data.build_english(corpus, tmp_path / "out_en_bad")
    assert not (tmp_path / "out_en_bad").exists()


def test_korean_invariance_oov_and_validation(tmp_path: Path) -> None:
    lex = tmp_path / "lex.txt"
    lex.write_text(
        "가나 1 1 1 1 g a n a\n가나 0.5 1 1 1 k a n a\n다라 1 1 1 1 d a r a\n",
        encoding="utf-8",
    )
    g1 = [
        ("0", "u1", "s1", "가나 미등록", 0, 1, 1),
        ("0", "u2", "s2", "가나 미등록", 0, 1, 0),
        ("1", "u5", "s4", "다라", 0, 0, 1),
        ("1", "u6", "s5", "다라", 0, 0, 0),
    ]
    g2 = [
        ("0", "u3", "s2", "가나 다라", 1, 0, 1),
        ("0", "u4", "s3", "가나 다라", 1, 0, 0),
        ("1", "u7", "s6", "가나", 0, 2, 1),
        ("1", "u8", "s7", "가나", 0, 2, 0),
    ]
    (z1, p1), (z2, p2) = (
        _make_ko_group(tmp_path / "a", n, r) for n, r in (("grp1", g1), ("grp2", g2))
    )
    (rz2, rp2), (rz1, rp1) = (
        _make_ko_group(
            tmp_path / "b",
            n,
            [(f"{p}{r[0]}", *r[1:]) for r in reversed(rs)],
            stale=True,
            alt=True,
        )
        for n, p, rs in (("ren_b", "x", g2), ("ren_a", "y", g1))
    )
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    assert (
        blind_data.main(
            [
                "korean",
                str(out1),
                "--group",
                str(z1),
                str(p1),
                "--group",
                str(z2),
                str(p2),
                "--dictionary",
                str(lex),
            ]
        )
        == 0
    )
    assert (
        blind_data.main(
            [
                "korean",
                str(out2),
                "--group",
                str(rz2),
                str(rp2),
                "--group",
                str(rz1),
                str(rp1),
                "--dictionary",
                str(lex),
            ]
        )
        == 0
    )
    for fn in ("dev.gold.jsonl", "test.gold.jsonl"):
        assert (out1 / fn).read_text(encoding="utf-8") == (out2 / fn).read_text(
            encoding="utf-8"
        )
    for fn in ("dev.prompts.jsonl", "test.prompts.jsonl"):
        r1, r2 = _read_jsonl(out1 / fn), _read_jsonl(out2 / fn)
        assert [(r["utterance_id"], r["text"], r["language"]) for r in r1] == [
            (r["utterance_id"], r["text"], r["language"]) for r in r2
        ]
        assert all(
            set(r) == {"utterance_id", "audio", "text", "language"}
            and r["language"] == "ko"
            and Path(r["audio"]).parent.name == "wavs"
            and Path(r["audio"]).is_relative_to((tmp_path / "b").resolve())
            for r in r2
        )
    dg, tg = _read_jsonl(out1 / "dev.gold.jsonl"), _read_jsonl(out1 / "test.gold.jsonl")
    dev_ids, test_ids = {r["utterance_id"] for r in dg}, {r["utterance_id"] for r in tg}
    assert not (dev_ids & test_ids) and not (
        {r["speaker"] for r in dg} & {r["speaker"] for r in tg}
    )
    assert all(
        (a in dev_ids) == (b in dev_ids)
        for a, b in (
            ("u1", "u2"),
            ("u2", "u3"),
            ("u3", "u4"),
            ("u5", "u6"),
            ("u7", "u8"),
        )
    )
    by_id = {r["utterance_id"]: r for r in dg + tg}
    assert (
        by_id["u1"]["words"]
        == [
            {
                "word": "가나",
                "phones": [
                    {"phone": p, "error": True if i == 1 else None}
                    for i, p in enumerate("gana")
                ],
            },
            {"word": "미등록", "phones": []},
        ]
        and by_id["u2"]["words"][0]["phones"][1]["error"] is False
    )
    assert (
        blind_data.build_korean(
            tmp_path / "out_ext",
            [
                _make_ko_group(tmp_path / "ext", n, r, ext=True)
                for n, r in (("g1", g1), ("g2", g2))
            ],
            lex,
        )["components"]
        == 3
    )
    assert all(
        Path(r["audio"]).parent.name.endswith("_ext") and Path(r["audio"]).is_file()
        for r in _read_jsonl(tmp_path / "out_ext" / "dev.prompts.jsonl")
    )
    bad = [
        (
            [("0", "b1", "s1", "가나", 0, 9, 1), ("0", "b2", "s2", "가나", 0, 0, 0)],
            {},
            "out of bounds",
        ),
        (
            [
                ("0", "b1", "s1", "가나 미등록", 1, 0, 1),
                ("0", "b2", "s2", "가나 미등록", 0, 0, 0),
            ],
            {},
            "out of bounds",
        ),
        ([("0", "b1", "s1", "가나", 0, 0, 1)], {}, "exact two"),
        (
            [("0", "b1", "s1", "가나", 0, 0, 1), ("0", "b2", "s2", "가나", 0, 0, 1)],
            {},
            "opposite labels",
        ),
        (
            [
                ("0", "b1", "s1", "가나", 0, 0, 1),
                ("0", "b2", "s2", "가나", 0, 0, 0),
                ("1", "b3", "s2", "가나", 0, 0, 1),
                ("1", "b4", "s3", "가나", 0, 0, 0),
            ],
            {},
            "components",
        ),
        (
            [("0", "b1", "s1", "가나", 0, 0, 1), ("0", "b2", "s2", "가나", 0, 0, 0)],
            {"cols": ("pair", "key")},
            "required columns",
        ),
        (
            [("0", "b1", "s1", "가나", 0, 0, 1), ("0", "b2", "s2", "가나", 0, 0, 0)],
            {"npz": ("key", "utterance")},
            "required keys",
        ),
    ]
    for i, (rows, kw, msg) in enumerate(bad):
        bz, bp = _make_ko_group(tmp_path / f"bad{i}", "g", rows, **kw)
        with pytest.raises(ValueError, match=msg):
            blind_data.build_korean(tmp_path / f"bad_out{i}", [(bz, bp)], lex)
        assert not (tmp_path / f"bad_out{i}").exists()
    with pytest.raises(ValueError, match="Duplicate utterance_id"):
        blind_data.build_korean(tmp_path / "dup_out", [(z1, p1), (z1, p1)], lex)
