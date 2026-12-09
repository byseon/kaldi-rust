from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from fractions import Fraction
import json
import math
import operator
from pathlib import Path
import re
import sys
from typing import Any

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

_ARPA_STRESS = re.compile(r"^([A-Za-z]+)[012]$")
_VALID_STATUS = frozenset({"ok", "success", "error"})
GoldEntry = tuple[str, list[tuple[str, bool, list[tuple[str, bool | None]]]]]
ScoreWords = list[tuple[str, list[tuple[str, float | None]]]]


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{tok}'")


def _req_str(obj: dict[str, Any], key: str, ctx: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{ctx}: invalid or missing '{key}'")
    return val


def _norm_phones(phones: list[tuple[str, Any]], english: bool) -> list[str]:
    return (
        [_ARPA_STRESS.sub(r"\1", p) for p, _ in phones]
        if english
        else [p for p, _ in phones]
    )


def _iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                raise ValueError(f"{path}:{lineno}: blank JSONL line")
            try:
                obj = json.loads(line, parse_constant=_reject_nonfinite)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: record must be a JSON object")
            yield lineno, obj


def _parse_words(raw_words: Any, ctx: str, utt_lang: str | None = None) -> list[Any]:
    if not isinstance(raw_words, list):
        raise ValueError(f"{ctx}: invalid or missing 'words'")
    out: list[Any] = []
    for wi, w in enumerate(raw_words):
        wctx = f"{ctx}:word[{wi}]"
        if not isinstance(w, dict) or not isinstance(w.get("phones"), list):
            raise ValueError(f"{wctx}: invalid word entry or 'phones'")
        text, phones = _req_str(w, "word", wctx).casefold(), []
        for pi, p in enumerate(w["phones"]):
            pctx = f"{wctx}:phone[{pi}]"
            if not isinstance(p, dict):
                raise ValueError(f"{pctx}: phone must be an object")
            ph = _req_str(p, "phone", pctx)
            if utt_lang is not None:
                if "error" not in p or (
                    p["error"] is not None and not isinstance(p["error"], bool)
                ):
                    raise ValueError(f"{pctx}: 'error' must be bool or null")
                phones.append((ph, p["error"]))
            else:
                val = p.get("error_score")
                if "error_score" in p and val is None:
                    phones.append((ph, None))
                    continue
                if (
                    "error_score" not in p
                    or isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                ):
                    raise ValueError(f"{pctx}: 'error_score' must be a finite number")
                phones.append((ph, float(val)))
        if utt_lang is None:
            out.append((text, phones))
        else:
            code = (
                (_req_str(w, "language", wctx) if "language" in w else utt_lang)
                .strip()
                .lower()
                .replace("_", "-")
            )
            out.append(
                (
                    text,
                    code == "en" or code.startswith("en-") or code == "english",
                    phones,
                )
            )
    return out


def load_gold(path: Path) -> dict[str, GoldEntry]:
    gold: dict[str, GoldEntry] = {}
    for lineno, row in _iter_jsonl(path):
        ctx = f"{path}:{lineno}"
        uid = _req_str(row, "utterance_id", ctx)
        if uid in gold:
            raise ValueError(f"{ctx}: duplicate utterance_id '{uid}'")
        utt_lang = _req_str(row, "language", ctx) if "language" in row else ""
        gold[uid] = (
            _req_str(row, "speaker", ctx),
            _parse_words(row.get("words"), ctx, utt_lang),
        )
    if not gold:
        raise ValueError(f"{path}: empty gold file")
    return gold


def load_scores(path: Path, known_ids: set[str]) -> dict[str, ScoreWords | None]:
    scores: dict[str, ScoreWords | None] = {}
    for lineno, row in _iter_jsonl(path):
        ctx = f"{path}:{lineno}"
        uid = _req_str(row, "utterance_id", ctx)
        if uid in scores or uid not in known_ids:
            raise ValueError(
                f"{ctx}: {'duplicate' if uid in scores else 'unknown'} utterance_id '{uid}'"
            )
        status, err = row.get("status"), row.get("error")
        if (
            status is not None
            and (not isinstance(status, str) or status not in _VALID_STATUS)
        ) or (err is not None and (not isinstance(err, str) or not err.strip())):
            raise ValueError(f"{ctx}: invalid 'status' or 'error'")
        if status == "error" or err is not None:
            if status in ("ok", "success") or row.get("words") not in (None, []):
                raise ValueError(f"{ctx}: malformed error row")
            scores[uid] = None
        else:
            scores[uid] = _parse_words(row.get("words"), ctx)
    return scores


def align_split(
    gold: dict[str, GoldEntry], scores: dict[str, ScoreWords | None], split: str
) -> tuple[list[int], list[float], dict[str, Any]]:
    y_true, y_score = [], []
    c = dict.fromkeys(
        (
            "unannotated_phones",
            "eligible_positive",
            "eligible_negative",
            "scored_positive",
            "scored_negative",
            "failed_utterances",
            "missing_utterances",
            "scored_utterances",
            "failed_phones",
            "missing_phones",
            "mismatched_phones",
            "null_score_phones",
        ),
        0,
    )
    for uid, (_, g_words) in gold.items():
        has_row, s_words = uid in scores, scores.get(uid)
        if not has_row or s_words is None:
            c["missing_utterances" if not has_row else "failed_utterances"] += 1
        utt_scored = False
        for idx, (g_word, is_en, g_phones) in enumerate(g_words):
            w_pos, w_neg = (
                sum(e is True for _, e in g_phones),
                sum(e is False for _, e in g_phones),
            )
            w_elig = w_pos + w_neg
            c["unannotated_phones"] += len(g_phones) - w_elig
            c["eligible_positive"] += w_pos
            c["eligible_negative"] += w_neg
            if not has_row or s_words is None:
                c["missing_phones" if not has_row else "failed_phones"] += w_elig
                continue
            sw = s_words[idx] if idx < len(s_words) else None
            if (
                sw is None
                or sw[0] != g_word
                or _norm_phones(g_phones, is_en) != _norm_phones(sw[1], is_en)
            ):
                c["mismatched_phones"] += w_elig
                continue
            for (_, err), (_, sc) in zip(g_phones, sw[1]):
                if err is not None:
                    if sc is None:
                        c["null_score_phones"] += 1
                        continue
                    y_true.append(int(err))
                    y_score.append(sc)
                    utt_scored = True
                    c["scored_positive" if err else "scored_negative"] += 1
        c["scored_utterances"] += int(utt_scored)
    if c["scored_positive"] == 0 or c["scored_negative"] == 0:
        raise ValueError(f"{split}: requires both positive and negative scored phones")
    elig, scored = (
        c["eligible_positive"] + c["eligible_negative"],
        c["scored_positive"] + c["scored_negative"],
    )
    return (
        y_true,
        y_score,
        {
            "utterances": len(gold),
            "speakers": len({spk for spk, _ in gold.values()}),
            "score_rows": len(scores),
            **c,
            "total_phones": elig + c["unannotated_phones"],
            "eligible_phones": elig,
            "scored_phones": scored,
            "unscored_phones": elig - scored,
            "unscored_positive": c["eligible_positive"] - c["scored_positive"],
            "unscored_negative": c["eligible_negative"] - c["scored_negative"],
            "overall_rate": scored / elig,
            "positive_rate": c["scored_positive"] / c["eligible_positive"],
            "negative_rate": c["scored_negative"] / c["eligible_negative"],
        },
    )


def select_threshold(y_true: list[int], y_score: list[float]) -> float:
    prec, rec, thresholds = precision_recall_curve(y_true, y_score)
    n_pos, best_num, best_den, best_thr = sum(y_true), -1, 1, float("-inf")
    for p, r, raw_t in zip(prec[:-1], rec[:-1], thresholds):
        t, tp = float(raw_t), round(float(r) * n_pos)
        num, den = (2 * tp, round(tp / float(p)) + n_pos) if tp > 0 else (0, 1)
        if num * best_den > best_num * den or (
            num * best_den == best_num * den and t > best_thr
        ):
            best_num, best_den, best_thr = num, den, t
    if not math.isfinite(best_thr):
        raise ValueError("Failed to select a finite threshold")
    return best_thr


def select_fpr_threshold(
    y_true: list[int], y_score: list[float], max_dev_fpr: float = 0.01
) -> tuple[float, int, int]:
    """Choose a cutoff on development controls. Scores tied at the cutoff stay unflagged."""
    if (
        isinstance(max_dev_fpr, bool)
        or not isinstance(max_dev_fpr, (int, float))
        or not math.isfinite(max_dev_fpr)
        or not (0.0 <= max_dev_fpr < 1.0)
    ):
        raise ValueError("max_dev_fpr must be a finite number in [0, 1)")
    neg_scores = [float(s) for y, s in zip(y_true, y_score) if y == 0]
    if not neg_scores or not all(math.isfinite(s) for s in neg_scores):
        raise ValueError("Requires finite negative scored phones")
    neg_scores.sort(reverse=True)
    max_fp = math.floor(len(neg_scores) * Fraction(str(max_dev_fpr)))
    return neg_scores[max_fp], max_fp, len(neg_scores)


def compute_metrics(
    y_true: list[int], y_score: list[float], threshold: float, strict: bool = False
) -> dict[str, Any]:
    cmp = operator.gt if strict else operator.ge
    tp = sum(y == 1 and cmp(s, threshold) for y, s in zip(y_true, y_score))
    fp = sum(y == 0 and cmp(s, threshold) for y, s in zip(y_true, y_score))
    tn, fn = len(y_true) - sum(y_true) - fp, sum(y_true) - tp
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "f1": (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "average_precision": float(average_precision_score(y_true, y_score)),
        "auroc": float(roc_auc_score(y_true, y_score)),
    }


def evaluate(
    dev_scores: str | Path,
    dev_gold: str | Path,
    test_scores: str | Path,
    test_gold: str | Path,
    output: str | Path,
    max_dev_fpr: float = 0.01,
) -> dict[str, Any]:
    ds_p, dg_p, ts_p, tg_p, out_p = map(
        Path, (dev_scores, dev_gold, test_scores, test_gold, output)
    )
    out_res, out_exists = out_p.resolve(), out_p.exists()
    if any(
        out_res == p.resolve() or (out_exists and p.exists() and out_p.samefile(p))
        for p in (ds_p, dg_p, ts_p, tg_p)
    ):
        raise ValueError(f"Output path must not equal any input path: {out_p}")
    dg, tg = load_gold(dg_p), load_gold(tg_p)
    if overlap_ids := set(dg) & set(tg):
        raise ValueError(
            f"Overlapping utterance_ids across dev/test: {sorted(overlap_ids)[:3]}"
        )
    if overlap_spk := {s for s, _ in dg.values()} & {s for s, _ in tg.values()}:
        raise ValueError(
            f"Overlapping speakers across dev/test: {sorted(overlap_spk)[:3]}"
        )
    ds, ts = load_scores(ds_p, set(dg)), load_scores(ts_p, set(tg))
    dev_y, dev_s, dev_cov = align_split(dg, ds, "dev")
    threshold = select_threshold(dev_y, dev_s)
    fpr_thr, max_dev_fp, dev_neg_n = select_fpr_threshold(dev_y, dev_s, max_dev_fpr)
    test_y, test_s, test_cov = align_split(tg, ts, "test")
    report = {
        "inputs": {
            "dev_scores": str(ds_p),
            "dev_gold": str(dg_p),
            "test_scores": str(ts_p),
            "test_gold": str(tg_p),
        },
        "threshold": {
            "value": threshold,
            "selected_on": "dev",
            "criterion": "max_f1",
            "tie_breaker": "higher_finite_threshold",
            "decision_rule": "error_score >= threshold",
        },
        "dev": {
            "coverage": dev_cov,
            "metrics": compute_metrics(dev_y, dev_s, threshold),
        },
        "test": {
            "coverage": test_cov,
            "metrics": compute_metrics(test_y, test_s, threshold),
        },
        "conservative_operating_point": {
            "threshold": {
                "value": fpr_thr,
                "selected_on": "dev_negatives",
                "criterion": "max_dev_fpr",
                "max_dev_fpr": max_dev_fpr,
                "max_dev_fp": max_dev_fp,
                "dev_negative_count": dev_neg_n,
                "comparator": ">",
                "decision_rule": "error_score > threshold",
                "test_fpr_policy": "measured_not_guaranteed",
            },
            "dev": compute_metrics(dev_y, dev_s, fpr_thr, strict=True),
            "test": compute_metrics(test_y, test_s, fpr_thr, strict=True),
        },
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline blind pronunciation-error evaluator."
    )
    for name in ("dev_scores", "dev_gold", "test_scores", "test_gold", "output"):
        parser.add_argument(name)
    parser.add_argument(
        "--max-dev-fpr",
        type=float,
        default=0.01,
        help="Experimental dev-negative FPR cap in [0, 1); test FPR is measured, not guaranteed (default: 0.01).",
    )
    evaluate(**vars(parser.parse_args(argv)))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
