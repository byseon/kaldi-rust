from __future__ import annotations
import csv, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "egs" / "gop_speechocean762"))
import mixgop


def _npz(p: Path, **kw) -> Path:
    np.savez(
        p,
        **{
            k: np.asarray(
                v, dtype=str if isinstance(v, list) and v and isinstance(v[0], str) else None
            )
            for k, v in kw.items()
        },
    )
    return p


def _meta(enc: str = "tiny/wavlm") -> dict[str, np.ndarray]:
    return {
        "meta_encoder_id": np.array(enc, str),
        "meta_encoder_revision": np.array("r1", str),
        "meta_layer": np.array(0, np.int64),
        "meta_pooling": np.array("center", str),
    }


def _emb(p: Path) -> tuple[list[str], np.ndarray]:
    with np.load(p, allow_pickle=False) as z:
        return list(z.files), z["embeddings"].copy()


@pytest.mark.parametrize("zz_total", [5.0, 9.0])
def test_fit_predict_guards_and_permuted_scores(tmp_path: Path, zz_total: float) -> None:
    pytest.importorskip("sklearn")
    joblib = pytest.importorskip("joblib")
    tk = ["u1:0:0", "u1:0:1", "u1:0:2", "u2:0:0", "u2:0:1", "u2:0:2", "u3:0:0"]
    tr = _npz(
        tmp_path / "tr.npz",
        key=tk,
        utterance=["u1"] * 3 + ["u2"] * 3 + ["u3"],
        speaker=["s1"] * 3 + ["s2"] * 3 + ["s3"],
        phone=["AA"] * 3 + ["IY"] * 3 + ["ZZ"],
        utterance_total=[9.5] * 6 + [zz_total],
        human_accuracy=[2.0] * 6 + [1.0],
    )
    tre = _npz(
        tmp_path / "tre.npz",
        key=tk,
        embeddings=np.array(
            [[0, 0], [0.1, -0.1], [-0.1, 0.1], [5, 5], [5.1, 4.9], [4.9, 5.1], [9, 9]], np.float32
        ),
        **_meta(),
    )
    mdl, o1, o2 = tmp_path / "m.joblib", tmp_path / "s1.csv", tmp_path / "s2.csv"
    mixgop.main(["fit", str(tr), str(tre), str(mdl), "--n-components", "2", "--threads", "1"])
    assert joblib.load(mdl)["coverage"]["missing"] == ["ZZ"]
    ek, emb = (
        ["u9:0:0", "u9:0:1", "u9:0:2"],
        np.array([[0.0, 0.0], [10.0, 10.0], [5.0, 5.0]], np.float32),
    )
    te = _npz(
        tmp_path / "te.npz",
        key=ek,
        utterance=["u9"] * 3,
        speaker=["s9"] * 3,
        phone=["AA", "AA", "IY"],
    )
    tee = _npz(tmp_path / "tee.npz", key=ek, embeddings=emb, **_meta())
    mixgop.main(["predict", str(mdl), str(te), str(tee), str(o1), "--threads", "1"])
    r1 = list(csv.reader(o1.read_text(encoding="utf-8").splitlines()))
    sc1 = {k: float(v) for k, v in r1[1:]}
    assert r1[0] == ["key", "mixgop"] and sc1["u9:0:0"] > sc1["u9:0:1"]
    tep = _npz(
        tmp_path / "tp.npz",
        key=[ek[1], ek[2], ek[0]],
        utterance=["u9"] * 3,
        speaker=["s9"] * 3,
        phone=["AA", "IY", "AA"],
    )
    teep = _npz(
        tmp_path / "tep.npz", key=[ek[2], ek[0], ek[1]], embeddings=emb[[2, 0, 1]], **_meta()
    )
    mixgop.main(["predict", str(mdl), str(tep), str(teep), str(o2), "--threads", "1"])
    r2 = list(csv.reader(o2.read_text(encoding="utf-8").splitlines()))
    assert [k for k, _ in r2[1:]] == [ek[1], ek[2], ek[0]] and {
        k: float(v) for k, v in r2[1:]
    } == pytest.approx(sc1)
    for i, (u, sp, ph, msg) in enumerate(
        [
            (["u9"] * 3, ["s9"] * 3, ["ZZ", "AA", "IY"], "unseen phone"),
            (["u9"] * 3, ["s1", "s9", "s9"], ["AA", "AA", "IY"], "speaker overlap"),
            (["u1", "u9", "u9"], ["s9"] * 3, ["AA", "AA", "IY"], "utterance overlap"),
        ]
    ):
        with pytest.raises(ValueError, match=msg):
            mixgop.main(
                [
                    "predict",
                    str(mdl),
                    str(_npz(tmp_path / f"b{i}.npz", key=ek, utterance=u, speaker=sp, phone=ph)),
                    str(tee),
                    str(tmp_path / "x.csv"),
                    "--threads",
                    "1",
                ]
            )


def test_fit_rejects_empty_coverage_and_max_samples_one(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")
    tk = ["u1:0:0", "u2:0:0"]
    tre = _npz(
        tmp_path / "tre.npz",
        key=tk,
        embeddings=np.array([[0.0, 0.0], [5.0, 5.0]], np.float32),
        **_meta(),
    )
    mdl = tmp_path / "m.joblib"
    tr_singletons = _npz(
        tmp_path / "tr1.npz",
        key=tk,
        utterance=["u1", "u2"],
        speaker=["s1", "s2"],
        phone=["AA", "ZZ"],
        utterance_total=[9.5, 9.5],
        human_accuracy=[2.0, 2.0],
    )
    with pytest.raises(ValueError, match="at least 2"):
        mixgop.main(["fit", str(tr_singletons), str(tre), str(mdl), "--threads", "1"])
    assert not mdl.exists()
    tr_pair = _npz(
        tmp_path / "tr2.npz",
        key=tk,
        utterance=["u1", "u2"],
        speaker=["s1", "s2"],
        phone=["AA", "AA"],
        utterance_total=[9.5, 9.5],
        human_accuracy=[2.0, 2.0],
    )
    with pytest.raises(ValueError, match="max-samples"):
        mixgop.main(
            ["fit", str(tr_pair), str(tre), str(mdl), "--max-samples", "1", "--threads", "1"]
        )
    assert not mdl.exists()


def test_fingerprint_and_interval_validation(tmp_path: Path) -> None:
    w1, w2 = tmp_path / "a.wav", tmp_path / "b.wav"
    w1.write_bytes(b"1234")
    w2.write_bytes(b"1234")
    k, w, s, e = (
        np.array(["u1:0:0", "u1:0:1"], str),
        np.array([str(w1)] * 2, str),
        np.array([0.0, 0.1]),
        np.array([0.1, 0.2]),
    )
    fp0 = mixgop._input_fingerprint(k, w, s, e)
    assert fp0 == mixgop._input_fingerprint(k, w, s, e)
    assert (
        len(
            {
                fp0,
                mixgop._input_fingerprint(np.array(["u1:0:0", "u1:0:9"], str), w, s, e),
                mixgop._input_fingerprint(k, np.array([str(w1), str(w2)], str), s, e),
                mixgop._input_fingerprint(k, w, s, np.array([0.1, 0.25])),
            }
        )
        == 4
    )
    os.utime(w1, ns=(w1.stat().st_atime_ns, w1.stat().st_mtime_ns + 2_000_000_000))
    assert fp0 != mixgop._input_fingerprint(k, w, s, e)
    mdir = tmp_path / "mdl"
    mdir.mkdir()
    wt = mdir / "model.safetensors"
    wt.write_bytes(b"abcd")
    mfp0 = mixgop._local_model_fingerprint(mdir)
    os.utime(wt, ns=(wt.stat().st_atime_ns, wt.stat().st_mtime_ns + 2_000_000_000))
    assert mfp0 != mixgop._local_model_fingerprint(mdir)
    mixgop._validate_intervals(np.array([0.0, 0.97]), np.array([0.05, 1.02]), 1.0)
    for sb, eb in [(-0.01, 0.1), (0.2, 0.2), (0.3, 0.2), (1.0, 1.02), (0.9, 1.1)]:
        with pytest.raises(ValueError):
            mixgop._validate_intervals(np.array([sb]), np.array([eb]), 1.0)


def test_extract_checkpoint_resume_and_discard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sf, torch = pytest.importorskip("soundfile"), pytest.importorskip("torch")
    w1, mdir = tmp_path / "u1.wav", tmp_path / "mdl"
    mdir.mkdir()
    wt = mdir / "model.safetensors"
    wt.write_bytes(b"w")
    sf.write(w1, np.zeros(16000, np.float32), 16000)
    calls, hs = [0], torch.arange(98, dtype=torch.float32).reshape(1, 49, 2)
    monkeypatch.setattr(
        mixgop,
        "_load_encoder",
        lambda *_: (
            lambda wav, **_: {"x": torch.zeros(1)},
            lambda **_: (calls.__setitem__(0, calls[0] + 1), SimpleNamespace(hidden_states=(hs,)))[
                1
            ],
            {"encoder_id": str(mdir), "encoder_revision": "r1", "layer": 0, "pooling": "center"},
        ),
    )
    ks, ss, es = ["u1:0:0", "u1:0:1", "u1:0:2"], [0.0, 0.97, 0.97], [0.05, 1.0, 1.02]
    d = _npz(tmp_path / "d.npz", key=ks, utterance=["u1"] * 3, wav=[str(w1)] * 3, start=ss, end=es)
    emb = tmp_path / "emb.npz"
    ckpt = emb.with_name(emb.name + ".ckpt.npz")
    cmd = ["extract", str(d), str(emb), "--model", str(mdir), "--layer", "0", "--threads", "1"]
    _npz(ckpt, key=ks, embeddings=np.full((3, 2), 999.0, np.float32), **_meta(str(mdir)))
    mixgop.main(cmd + ["--checkpoint-every", "1"])
    files, vals = _emb(emb)
    assert (
        calls[0] == 1
        and "ckpt_model_fp" not in files
        and np.allclose(vals, [[2, 3], [96, 97], [96, 97]])
    )
    fp = {
        "ckpt_input_fp": np.array(
            mixgop._input_fingerprint(
                np.array(ks, str), np.array([str(w1)] * 3, str), np.array(ss), np.array(es)
            ),
            str,
        ),
        "ckpt_model_fp": np.array(mixgop._local_model_fingerprint(mdir), str),
    }
    _npz(ckpt, key=ks, embeddings=np.full((3, 2), 4.0, np.float32), **fp, **_meta(str(mdir)))
    mixgop.main(cmd)
    assert calls[0] == 1 and np.allclose(_emb(emb)[1], 4.0)
    _npz(ckpt, key=ks, embeddings=np.full((3, 2), 7.0, np.float32), **fp, **_meta(str(mdir)))
    os.utime(wt, ns=(wt.stat().st_atime_ns, wt.stat().st_mtime_ns + 2_000_000_000))
    mixgop.main(cmd)
    assert calls[0] == 2 and np.allclose(_emb(emb)[1], [[2, 3], [96, 97], [96, 97]])
