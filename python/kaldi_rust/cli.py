"""Kaldi recipe entry points backed by the Rust extension."""

import argparse
import array
import contextlib
import math
import shlex
import struct
import subprocess
import sys
import wave
from pathlib import Path

from . import _native, word_errors


def _specifier(spec, kind, allowed):
    flags, colon, value = spec.partition(":")
    name, *options = flags.split(",")
    if not colon or not value or name != kind or set(options) - set(allowed):
        raise ValueError(f"unsupported {kind} specifier: {spec}")
    return value, set(options)


@contextlib.contextmanager
def _input(name):
    if name == "-":
        yield sys.stdin.buffer
    elif name.rstrip().endswith("|"):
        # Kaldi rxfilenames ending in '|' are shell commands in a trusted recipe.
        process = subprocess.Popen(name.rstrip()[:-1], shell=True, stdout=subprocess.PIPE)
        try:
            with process.stdout as stream:
                yield stream
        finally:
            status = process.wait()
        if status:
            raise OSError(f"input command exited with status {status}: {name}")
    else:
        with open(name, "rb") as stream:
            yield stream


def _records(stream):
    for number, line in enumerate(stream, 1):
        fields = line.decode().split(maxsplit=1)
        if not fields:
            raise ValueError(f"empty record at line {number}")
        yield fields[0], fields[1].strip() if len(fields) > 1 else ""


def _transcripts(spec):
    source, _ = _specifier(spec, "ark", {"p", "t", "s", "cs"})
    with _input(source) as stream:
        for key, words in _records(stream):
            yield key, words.split()


def _scoring(argv):
    parser = argparse.ArgumentParser(prog="compute-wer")
    parser.add_argument("--mode", choices=("strict", "present", "all"), default="strict")
    parser.add_argument("--text", choices=("true", "false"), default="false")
    parser.add_argument("reference")
    parser.add_argument("hypothesis")
    # Upstream accepts a bare --text before the positional arguments.
    args = parser.parse_args(["--text=true" if arg == "--text" else arg for arg in argv])
    hypotheses = {}
    for key, words in _transcripts(args.hypothesis):
        if key in hypotheses:
            raise ValueError(f"duplicate hypothesis for {key}")
        hypotheses[key] = words
    ins = deleted = subs = words = sentences = wrong = missing = 0
    for key, ref in _transcripts(args.reference):
        hyp = hypotheses.get(key)
        if hyp is None:
            missing += 1
            if args.mode == "strict":
                raise ValueError(f"no hypothesis for key {key}")
            if args.mode == "present":
                continue
            hyp = []
        i, d, s = word_errors(ref, hyp)
        ins += i
        deleted += d
        subs += s
        words += len(ref)
        sentences += 1
        wrong += ref != hyp
    errors = ins + deleted + subs
    wer = 100 * errors / words if words else (math.inf if errors else math.nan)
    ser = 100 * wrong / sentences if sentences else math.nan
    partial = " [PARTIAL]" if missing else ""
    print(f"%WER {wer:.2f} [ {errors} / {words}, {ins} ins, {deleted} del, {subs} sub ]{partial}")
    print(f"%SER {ser:.2f} [ {wrong} / {sentences} ]")
    print(f"Scored {sentences} sentences, {missing} not present in hyp.")


def compute_wer():
    try:
        _scoring(sys.argv[1:])
    except (OSError, ValueError) as exc:
        sys.exit(f"compute-wer: {exc}")


def _config_args(argv):
    # Kaldi reads configuration files first; command-line flags take precedence.
    config = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config.add_argument("--config", type=Path)
    options, remaining = config.parse_known_args(argv)
    if not options.config:
        return remaining
    return shlex.split(options.config.read_text(), comments=True) + remaining


def _mfcc(argv):
    parser = argparse.ArgumentParser(prog="compute-mfcc-feats", allow_abbrev=False)
    parser.add_argument("--use-energy", choices=("true", "false"), default="true")
    parser.add_argument("--dither", type=float, default=1.0)
    parser.add_argument("--sample-frequency", type=float, default=16000)
    parser.add_argument("--num-mel-bins", type=int, default=23)
    parser.add_argument("--num-ceps", type=int, default=13)
    parser.add_argument("--low-freq", type=float, default=20.0)
    parser.add_argument("--high-freq", type=float, default=0.0)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--write-utt2dur", help="write utterance durations to ark,t:<file>")
    parser.add_argument("wav_scp")
    parser.add_argument("features_ark")
    args = parser.parse_args(_config_args(argv))
    preset = (args.num_mel_bins, args.num_ceps, args.low_freq, args.high_freq)
    hires = preset == (40, 40, 20, -400)
    standard = preset == (23, 13, 20, 0) and args.sample_frequency in (8000, 16000)
    if not (standard or (hires and args.sample_frequency == 16000)):
        raise ValueError("supported configurations are the 8 kHz YesNo and 16 kHz mini LibriSpeech MFCC presets")
    if not math.isfinite(args.dither) or args.dither < 0:
        raise ValueError("dither must be finite and nonnegative")
    extractor = _native._MfccExtractor(args.use_energy == "true", args.dither, hires, sample_rate=int(args.sample_frequency))
    scp, flags = _specifier(args.wav_scp, "scp", {"p", "s", "cs"})
    dest, _ = _specifier(args.features_ark, "ark", set())
    done = 0
    with contextlib.ExitStack() as stack:
        durations = None
        if args.write_utt2dur:
            name, opts = _specifier(args.write_utt2dur, "ark", {"t"})
            if "t" not in opts or name == "-":
                raise ValueError("expected a text file for --write-utt2dur")
            durations = stack.enter_context(open(name, "w", encoding="utf-8"))
        ark = sys.stdout.buffer if dest == "-" else stack.enter_context(open(dest, "wb"))
        listing = stack.enter_context(_input(scp))
        for key, filename in _records(listing):
            try:
                with _input(filename) as stream, wave.open(stream, "rb") as wav:
                    if wav.getsampwidth() != 2 or wav.getnchannels() != 1 or wav.getframerate() != args.sample_frequency:
                        raise ValueError(f"expected {args.sample_frequency:g} Hz mono PCM16 WAV")
                    samples = array.array("h", wav.readframes(wav.getnframes()))
                    if sys.byteorder != "little":
                        samples.byteswap()
                frames = extractor.compute(samples)
            except (ValueError, OSError, EOFError, wave.Error) as exc:
                if "p" not in flags:
                    raise
                print(f"skipping {key}: {exc}", file=sys.stderr)
                continue
            ark.write(key.encode() + b" \0BFM ")
            ark.write(struct.pack("<BiBi", 4, len(frames), 4, args.num_ceps if frames else 0))
            values = array.array("f", (x for row in frames for x in row))
            if sys.byteorder != "little":
                values.byteswap()
            ark.write(values.tobytes())
            if durations is not None:
                print(key, format(len(samples) / args.sample_frequency, ".6g"), file=durations)
            done += 1
    print(f"Computed features for {done} utterances.", file=sys.stderr)
    return 0 if done else 1


def compute_mfcc_feats():
    try:
        return _mfcc(sys.argv[1:])
    except (OSError, ValueError, EOFError, wave.Error) as exc:
        sys.exit(f"compute-mfcc-feats: {exc}")
