#!/usr/bin/env python3
"""Korean minimal-pair HMM probe and Stage14 train/test NPZ builder."""

from __future__ import annotations
import argparse, csv, json, math, re, sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import numpy as np

try:
    from .korean_data import Wavs, read_labels, read_lex, select_pairs, select_train
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from korean_data import Wavs, read_labels, read_lex, select_pairs, select_train
try:
    from kaldi_rust.codeswitch import alignment_session
except ImportError:
    alignment_session = None

SILENCE = {"", "SIL", "SP", "SPN", "NSN", "OOV", "<EPS>", "<SIL>", "<SPN>", "<UNK>", "<OOV>"}
_TAG_RE = re.compile(r"^[a-z0-9_]+$")


def _base(phone: str | None) -> str:
    return re.sub(r"_[BIES]$", "", str(phone or "").strip())


def _reason(exc: Exception) -> str:
    msg = str(exc).strip()
    return msg if isinstance(exc, ValueError) and _TAG_RE.fullmatch(msg) else type(exc).__name__


def score_metrics(y: np.ndarray, sc: np.ndarray) -> dict[str, float]:
    c, k, pos, neg = sc[0::2], sc[1::2], sc[y == 1][:, None], sc[y == 0][None, :]
    order = np.argsort(-sc, kind="mergesort")
    ys, ss = y[order], sc[order]
    idx = np.r_[np.flatnonzero(np.diff(ss)), ys.size - 1]
    tps = np.cumsum(ys)[idx]
    return {
        "paired_win": float(np.mean((c > k) + 0.5 * (c == k))),
        "auroc": float(np.mean((pos > neg) + 0.5 * (pos == neg))),
        "ap": float(np.sum(np.diff(np.r_[0.0, tps / float(ys.sum())]) * (tps / (idx + 1)))),
    }


def _word_token(word, lex):
    token = {"lang": "ko", "word": word}
    if word in lex:
        token["pronunciations"] = [" ".join(lex[word])]
    return token


def _score_target(align, wavs, row: dict, wi: int, pi: int, target: str, rival: str, lex: dict):
    prompt = row["prompt"]
    if not 0 <= wi < len(prompt) or prompt[wi] not in lex:
        raise ValueError("word_missing")
    tokens = [_word_token(w, lex) for w in prompt]
    tokens[wi]["phone_alternatives"] = {target: [rival]}
    wav = str(Path(wavs.path(row["id"])).resolve())
    words = align(wav, tokens, score_candidates=True).get("words") or ()
    if wi >= len(words) or not (0 <= pi < len(words[wi].get("phones") or ())):
        raise ValueError("aligned_index_oob")
    p_info = words[wi]["phones"][pi]
    if not (
        math.isfinite(s := float(p_info["start"]))
        and math.isfinite(e := float(p_info["end"]))
        and e > s
    ):
        raise ValueError("invalid_phone_times")
    t_base, r_base, aligned = _base(target), _base(rival), _base(p_info.get("phone"))
    if aligned != t_base:
        raise ValueError("aligned_phone_mismatch")
    exact, base = {}, {}
    for cand in p_info.get("candidates") or ():
        cp = (c,) if isinstance(c := cand.get("phones"), str) else tuple(c or ())
        if (
            len(cp) == 1
            and (d := cand.get("forward_log_score_delta_per_frame")) is not None
            and math.isfinite(v := float(d))
        ):
            exact[cp[0]], base[_base(cp[0])] = v, v
    t_d, r_d = exact.get(target, base.get(t_base)), exact.get(rival, base.get(r_base))
    if t_d is None or r_d is None:
        raise ValueError("missing_candidate_score")
    return (
        (f"{row['id']}:{wi}:{pi}", row["id"], row["speaker"], t_base, wav, s, e),
        t_d - r_d,
        t_d,
        r_d,
    )


def _align_train(align, wavs, row: dict, lex: dict) -> list[tuple]:
    wav = str(Path(wavs.path(row["id"])).resolve())
    out = []
    for wi, w_res in enumerate(
        align(wav, [_word_token(w, lex) for w in row["prompt"]]).get("words") or ()
    ):
        for pi, p in enumerate(w_res.get("phones") or ()):
            phone = _base(p.get("phone"))
            if (
                phone.upper() not in SILENCE
                and math.isfinite(s := float(p["start"]))
                and math.isfinite(e := float(p["end"]))
                and e > s
            ):
                out.append((f"{row['id']}:{wi}:{pi}", row["id"], row["speaker"], phone, wav, s, e))
    if not out:
        raise ValueError("empty_alignment")
    return out


def _save_npz(path: Path, rows: list[tuple], with_total: bool) -> None:
    cols = list(zip(*rows)) if rows else [()] * 7
    data = {
        k: np.asarray(cols[i], dtype=str)
        for i, k in enumerate(("key", "utterance", "speaker", "phone", "wav"))
    }
    data |= {
        "start": np.asarray(cols[5], dtype=np.float64),
        "end": np.asarray(cols[6], dtype=np.float64),
    }
    if with_total:
        data["utterance_total"] = np.full(len(rows), 10, dtype=np.int64)
    np.savez(path, **data)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Korean HMM candidate-scoring probe")
    for a in (
        "labels_zip",
        "wavs_zip",
        "ko_model",
        "ko_dict",
        "workdir",
        "--train-labels",
        "--train-wavs",
    ):
        ap.add_argument(a)
    ap.add_argument("--train-limit", type=int, default=150)
    ap.add_argument("--limit", type=int, default=45)
    args = ap.parse_args(argv)
    if bool(args.train_labels) != bool(args.train_wavs):
        ap.error("supply --train-labels and --train-wavs together")
    (workdir := Path(args.workdir).resolve()).mkdir(parents=True, exist_ok=True)
    lex, rows = read_lex(Path(args.ko_dict)), read_labels(Path(args.labels_zip))
    pairs = select_pairs(rows, lex, args.limit)
    pair_rows = [r for c, k, *_ in pairs for r in (c, k)]
    test_spks, test_ids = {r["speaker"] for r in pair_rows}, {r["id"] for r in pair_rows}
    train_src = read_labels(Path(args.train_labels)) if args.train_labels else []
    train_rows = select_train(
        [r for r in train_src if r["id"] not in test_ids], test_spks, args.train_limit, seed=762
    )
    if any(r["speaker"] in test_spks or r["id"] in test_ids for r in train_rows):
        raise RuntimeError("train_test_leakage")
    test_out, train_out, probe_rows, pair_fail, train_fail, train_ok = (
        [],
        [],
        [],
        Counter(),
        Counter(),
        0,
    )
    if pairs:
        align_ctx = (
            alignment_session
            or __import__("kaldi_rust.codeswitch", fromlist=["alignment_session"]).alignment_session
        )
        vocab = [
            _word_token(w, lex)
            for w in sorted({w for r in (*train_rows, *pair_rows) for w in r["prompt"] if w})
        ]
        with ExitStack() as stack:
            test_wavs = stack.enter_context(Wavs(Path(args.wavs_zip), workdir / "wavs"))
            same = (
                not args.train_wavs
                or Path(args.train_wavs).resolve() == Path(args.wavs_zip).resolve()
            )
            train_wavs = (
                test_wavs
                if same
                else stack.enter_context(Wavs(Path(args.train_wavs), workdir / "train_wavs"))
            )
            align = stack.enter_context(
                align_ctx(
                    vocab,
                    {"ko": str(args.ko_model)},
                    {"ko": str(args.ko_dict)},
                    g2p_engines={"ko": "g2pk2"},
                )
            )
            for case_row, ctrl_row, wi, pi, target, rival in pairs:
                try:
                    c_res = _score_target(align, test_wavs, case_row, wi, pi, target, rival, lex)
                    k_res = _score_target(align, test_wavs, ctrl_row, wi, pi, target, rival, lex)
                except Exception as exc:
                    pair_fail[_reason(exc)] += 1
                else:
                    pair_i = len(probe_rows) // 2
                    for flag, (npz, m, t, r) in ((1, c_res), (0, k_res)):
                        test_out.append(npz)
                        probe_rows.append(
                            {
                                "key": npz[0],
                                "pair": pair_i,
                                "case": flag,
                                "margin": m,
                                "target_delta": t,
                                "rival_delta": r,
                            }
                        )
            for row in train_rows if probe_rows else ():
                try:
                    train_out.extend(_align_train(align, train_wavs, row, lex))
                    train_ok += 1
                except Exception as exc:
                    train_fail[_reason(exc)] += 1
    metrics = {}
    if probe_rows:
        if args.train_labels:
            _save_npz(workdir / "train.npz", train_out, with_total=True)
        else:
            (workdir / "train.npz").unlink(missing_ok=True)
        _save_npz(workdir / "test.npz", test_out, with_total=False)
        with (workdir / "probe.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(
                fh, fieldnames=["key", "pair", "case", "margin", "target_delta", "rival_delta"]
            )
            w.writeheader()
            w.writerows(probe_rows)
        y = np.asarray([r["case"] for r in probe_rows], dtype=np.int64)
        metrics = {
            n: score_metrics(y, np.asarray([-r[f] for r in probe_rows], dtype=np.float64))
            for n, f in (("-margin", "margin"), ("-target_delta", "target_delta"))
        }
    else:
        for name in ("train.npz", "test.npz", "probe.csv"):
            (workdir / name).unlink(missing_ok=True)
    counts = {
        "pairs_selected": len(pairs),
        "pairs_succeeded": len(probe_rows) // 2,
        "pairs_failed": sum(pair_fail.values()),
        "test_rows": len(test_out),
        "test_utterances": len({r[1] for r in test_out}),
        "test_speakers": len({r[2] for r in test_out}),
        "train_utterances_selected": len(train_rows),
        "train_utterances_succeeded": train_ok,
        "train_utterances_failed": sum(train_fail.values()),
        "train_rows": len(train_out),
        "train_speakers": len({r[2] for r in train_out}),
    }
    (workdir / "report.json").write_text(
        json.dumps(
            {
                "counts": counts,
                "metrics": metrics,
                "failure_reasons": dict(sorted(pair_fail.items())),
                "train_failure_reasons": dict(sorted(train_fail.items())),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if probe_rows and (not args.train_labels or train_out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
