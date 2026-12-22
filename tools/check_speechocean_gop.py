"""Evaluate a small, deterministic SpeechOcean762 substitution probe on the test split."""
import argparse
import json
import math
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

# The 39 English ARPAbet phones. Compare one stress-matched form per base phone.
VOWELS = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()
CONSONANTS = "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
BASE_PHONES = sorted(VOWELS + CONSONANTS)


def base(phone):
    return re.sub(r"[012]$", "", phone)


def inventory(target):
    stress = target[-1] if target[-1] in "012" else "0"
    return [phone + stress if phone in VOWELS else phone for phone in BASE_PHONES]


def sample(corpus, limit):
    labels = json.loads((corpus / "resource/scores.json").read_text())
    selected = []
    speakers = set()
    for line in sorted((corpus / "test/wav.scp").read_text().splitlines()):
        key, filename = line.split()
        speaker = Path(filename).parent.name
        if speaker in speakers:
            continue
        words = labels[key]["words"]
        if any(phone not in inventory(phone) for w in words for phone in w["phones"]):
            continue
        errors = []
        controls = []
        for wi, word in enumerate(words):
            for mark in word.get("mispronunciations", []):
                i = mark["index"]
                actual = mark["pronounced-phone"]
                expected = base(word["phones"][i])
                if (actual in BASE_PHONES and actual != expected and
                        expected == mark["canonical-phone"] and word["phones-accuracy"][i] < 0.5):
                    errors.append((wi, i, actual))
            controls.extend((wi, i, base(phone)) for i, phone in enumerate(word["phones"])
                            if word["phones-accuracy"][i] == 2)
        if not errors or not controls:
            continue
        wi, pi, _ = errors[0]
        target = base(words[wi]["phones"][pi])
        control = next((c for c in controls if c[2] == target), controls[0])
        selected.append((key, filename, words, errors[0], control))
        speakers.add(speaker)
        if len(selected) == limit:
            break
    if len(selected) != limit:
        raise ValueError(f"Only {len(selected)} eligible speakers for requested {limit}")
    return selected


def run(corpus, model, limit, cli, work):
    probes = sample(corpus, limit)
    jobs = []
    for key, filename, words, error, control in probes:
        tokens = [dict(word=w["text"], lang="en", pronunciations=[" ".join(w["phones"])])
                  for w in words]
        for wi, pi, _ in (error, control):
            target = words[wi]["phones"][pi]
            tokens[wi].setdefault("phone_alternatives", {})[target] = inventory(target)
        transcript = work / f"{key}.transcript.json"
        transcript.write_text(json.dumps(tokens))
        jobs.append(dict(audio=str(corpus / filename), transcript=str(transcript),
                         output=str(work / f"{key}.json")))
    manifest = work / "batch.jsonl"
    manifest.write_text("".join(json.dumps(job) + "\n" for job in jobs))
    command = [cli] if cli else ["rust-mfa", "multilingual"]
    subprocess.run([*command, "--model", f"en={model}", "--batch", str(manifest), "--score-candidates"],
                   check=True)
    rows = []
    for key, _, words, error, control in probes:
        aligned = json.loads((work / f"{key}.json").read_text())["words"]
        for kind, (wi, pi, actual) in (("substitution", error), ("control", control)):
            word = aligned[wi]
            assert [p["phone"] for p in word["phones"]] == words[wi]["phones"]
            phone = word["phones"][pi]
            candidates = phone["candidates"]
            assert {base(c["phones"][0]) for c in candidates} == set(BASE_PHONES)
            finite = [c for c in candidates if c["forward_log_score"] is not None]
            if finite:
                assert math.isclose(sum(c["relative_probability"] for c in candidates), 1)
            else:
                assert all(c["relative_probability"] is None for c in candidates)
            best = max((c["forward_log_score"] for c in finite), default=None)
            best_phones = [base(c["phones"][0]) for c in finite if c["forward_log_score"] == best]
            by_phone = {base(c["phones"][0]): c for c in candidates}
            target = base(phone["phone"])
            frames = phone["end_frame"] - phone["start_frame"]
            assert frames > 0 and phone["frame_count"] == frames
            for c in finite:
                if len(finite) > 1:
                    assert math.isclose(c["gop"], (c["forward_log_score"] - best) / frames)
                else:
                    assert c["gop"] is None
            canonical = by_phone[target]
            human = by_phone[actual]
            rows.append(dict(utterance=key, kind=kind, word=word["word"], phone_index=pi,
                             target=target, annotated=actual, human_score=words[wi]["phones-accuracy"][pi],
                             start=phone["start"], end=phone["end"], frames=frames,
                             top=best_phones, target_probability=canonical["relative_probability"],
                             target_gop=canonical["gop"], annotated_probability=human["relative_probability"],
                             annotation_beats_target=(human["forward_log_score"] is not None and
                                 (canonical["forward_log_score"] is None or
                                  human["forward_log_score"] > canonical["forward_log_score"]))))
    summary = {}
    for kind in ("substitution", "control"):
        group = [r for r in rows if r["kind"] == kind]
        gops = [r["target_gop"] for r in group if r["target_gop"] is not None]
        summary[kind] = dict(count=len(group), top_includes_annotation=sum(r["annotated"] in r["top"] for r in group),
                             annotation_beats_target=sum(r["annotation_beats_target"] for r in group),
                             finite_target_gop=len(gops), median_target_gop=statistics.median(gops) if gops else None)
    return dict(summary=summary, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="SpeechOcean762 root with resource/, test/ and WAVE/")
    parser.add_argument("model", type=Path, help="English US ARPA MFA model archive")
    parser.add_argument("output", type=Path, help="JSON report")
    parser.add_argument("--speakers", type=int, default=20)
    parser.add_argument("--cli", help="override rust-mfa multilingual with a standalone executable")
    args = parser.parse_args()
    if args.speakers < 1:
        parser.error("--speakers must be positive")
    with tempfile.TemporaryDirectory() as directory:
        result = run(args.corpus.resolve(), args.model.resolve(), args.speakers, args.cli, Path(directory))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
