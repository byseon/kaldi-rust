from contextlib import nullcontext
import json
from pathlib import Path
import pytest


def test_korean_probe_rerun_clears_stale_outputs(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "egs/gop_speechocean762"))
    import korean_probe as kp

    stale = [tmp_path / name for name in ("train.npz", "test.npz", "probe.csv")]
    caches = [tmp_path / "wavs" / "a.wav", tmp_path / "train_wavs" / "b.wav"]
    for path in (*stale, *caches):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stale")
    for attr, val in (
        ("read_lex", lambda _: {}),
        ("read_labels", lambda _: []),
        ("select_train", lambda *_, **__: []),
        ("Wavs", lambda *_: nullcontext()),
        ("alignment_session", lambda *_, **__: nullcontext()),
    ):
        monkeypatch.setattr(kp, attr, val)
    c, k = ({"id": x, "speaker": x, "prompt": ["w"]} for x in ("c", "k"))

    def fake_score(_a, _w, r, *_):
        return ((f"{r['id']}:0:0", r["id"], r["speaker"], "A", "/a.wav", 0.0, 0.1), 1.0, 0.0, -1.0)

    monkeypatch.setattr(kp, "select_pairs", lambda *_: [(c, k, 0, 0, "A", "B")])
    monkeypatch.setattr(kp, "_score_target", fake_score)
    argv = ["labels.zip", "wavs.zip", "ko_model", "ko_dict", str(tmp_path)]
    assert kp.main(argv) == 0 and not stale[0].exists() and stale[1].exists() and stale[2].exists()
    stale[0].write_bytes(b"stale")
    monkeypatch.setattr(kp, "select_pairs", lambda *_: [])
    assert kp.main([*argv, "--train-labels", "tl.zip", "--train-wavs", "tw.zip"]) == 1
    assert all(not p.exists() for p in stale) and all(w.exists() for w in caches)
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["metrics"] == {}
