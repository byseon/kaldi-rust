"""Transcript alignment and utterance bootstrap statistics for Kaldi recipe scoring."""
import argparse
import sys

from . import _native, word_errors
from .cli import _specifier, _transcripts
from .feature_cli import _output


def _hypotheses(spec):
    hypotheses = {}
    for key, sentence in _transcripts(spec):
        if key in hypotheses:
            raise ValueError(f"duplicate hypothesis for {key}")
        hypotheses[key] = sentence
    return hypotheses


def align_text():
    parser = argparse.ArgumentParser(prog="align-text")
    parser.add_argument("--special-symbol", default="<eps>")
    parser.add_argument("--separator", default=";")
    parser.add_argument("reference")
    parser.add_argument("hypothesis")
    parser.add_argument("output")
    args = parser.parse_args()
    try:
        hyps = _hypotheses(args.hypothesis)
        name, _ = _specifier(args.output, "ark", {"t"})
        done = 0
        with _output(name) as output:
            for key, ref in _transcripts(args.reference):
                if key not in hyps:
                    print(f"align-text: missing hypothesis for {key}", file=sys.stderr)
                    continue
                hyp = hyps[key]
                if args.special_symbol in ref or args.special_symbol in hyp:
                    raise ValueError(f"special symbol occurs in transcript {key}")
                if any(not word.isprintable() for word in (*ref, *hyp)):
                    raise ValueError(f"unprintable token in transcript {key}")
                pairs = _native._align_words(ref, hyp, args.special_symbol)
                separator = " " + args.separator + " "
                alignment = separator.join(a + " " + b for a, b in pairs)
                record = key + " " + (alignment + " " if pairs else "") + "\n"
                output.write(record.encode())
                done += 1
        return 0 if done else 1
    except (OSError, ValueError) as exc:
        sys.exit(f"align-text: {exc}")


def compute_wer_bootci():
    parser = argparse.ArgumentParser(prog="compute-wer-bootci")
    parser.add_argument("--mode", choices=("strict", "all", "present"), default="strict")
    parser.add_argument("--replications", type=int, default=10000)
    parser.add_argument("reference")
    parser.add_argument("hypothesis")
    parser.add_argument("second", nargs="?")
    args = parser.parse_args()
    if args.replications <= 0:
        parser.error("--replications must be positive")
    try:
        systems = [_hypotheses(args.hypothesis)]
        if args.second:
            systems.append(_hypotheses(args.second))
        rows = []
        for key, ref in _transcripts(args.reference):
            if any(key not in hyp for hyp in systems):
                if args.mode == "present":
                    continue
                if args.mode == "strict":
                    raise ValueError(f"missing hypothesis for {key}")
            errors = [sum(word_errors(ref, hyp.get(key, []))) for hyp in systems]
            rows.append((len(ref), errors[0], errors[-1]))
        intervals, improvement = _native._bootstrap_wer(rows, args.replications, bool(args.second))
        for i, (mean, radius) in enumerate(intervals, 1):
            print(f"Set{i}: %WER {100*mean:.2f} 95% Conf Interval [ {100*(mean-radius):.2f}, {100*(mean+radius):.2f} ]")
        if args.second:
            print(f"Probability of Set2 improving Set1: {100*improvement:.2f}")
    except (OSError, ValueError) as exc:
        sys.exit(f"compute-wer-bootci: {exc}")
