"""Offline Kaldi pitch extraction from PCM16 wave tables and feature archives."""
import array
import sys
import wave

from . import _native
from .feature_cli import _objects, iter_matrices, matrix_writer
from .feature_tools_cli import _args, _command, _parser, _source_output


def _waveform(stream):
    try:
        with wave.open(stream, "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise ValueError("expected 16-bit PCM WAV input")
            channels = wav.getnchannels()
            rate = wav.getframerate()
            samples = array.array("h")
            while chunk := wav.readframes(16384):
                samples.frombytes(chunk)
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"invalid WAV: {exc}") from exc
    if sys.byteorder != "little":
        samples.byteswap()
    return rate, samples if channels == 1 else samples[::channels]


def _arguments(name, extract, process):
    p = _parser(name)
    booleans = []
    if extract:
        defaults = {
            "sample-frequency": 16000., "frame-length": 25., "frame-shift": 10.,
            "preemphasis-coefficient": 0., "min-f0": 50., "max-f0": 400.,
            "soft-min-f0": 10., "penalty-factor": 0.1, "lowpass-cutoff": 1000.,
            "resample-frequency": 4000., "delta-pitch": 0.005, "nccf-ballast": 7000.,
            "lowpass-filter-width": 1, "upsample-filter-width": 5, "recompute-frame": 500,
            "max-frames-latency": 0,
        }
        for opt, default in defaults.items():
            p.add_argument("--" + opt, type=type(default), default=default)
        p.add_argument("--snip-edges", choices=("true", "false"), default="true")
        booleans.append("snip-edges")
        p.add_argument("--frames-per-chunk", choices=(0,), type=int, default=0,
                       help="process the complete waveform as one chunk")
        for opt in ("simulate-first-pass-online", "nccf-ballast-online"):
            p.add_argument("--" + opt, choices=("false",), default="false")
            booleans.append(opt)
    if process:
        defaults = {
            "pitch-scale": 2., "pov-scale": 2., "pov-offset": 0., "delta-pitch-scale": 10.,
            "delta-pitch-noise-stddev": 0.005, "normalization-left-context": 75,
            "normalization-right-context": 75, "delta-window": 2, "delay": 0,
        }
        for opt, default in defaults.items():
            p.add_argument("--" + opt, type=type(default), default=default)
        for opt in ("add-pov-feature", "add-normalized-log-pitch", "add-delta-pitch", "add-raw-log-pitch"):
            p.add_argument("--" + opt, choices=("true", "false"),
                           default="false" if opt == "add-raw-log-pitch" else "true")
            booleans.append(opt)
        if not extract:
            p.add_argument("--srand", type=int, default=0)
    _source_output(p)
    args = _args(p, *booleans)
    for opt in booleans:
        field = opt.replace("-", "_")
        setattr(args, field, getattr(args, field) == "true")
    return args


def _pitch(name, *, extract, process):
    args = _arguments(name, extract, process)
    extractor = _native._PitchExtractor(args) if extract else None
    # The standalone postprocessor calls srand(0). The combined command uses
    # the C library's default process seed (equivalent to srand(1)).
    processor = _native._PitchProcessor(args, getattr(args, "srand", 1) & 0xffffffff) if process else None
    records = _objects(args.source, _waveform) if extract else iter_matrices(args.source)
    done = 0
    with matrix_writer(args.output) as write:
        for key, data in records:
            if extract:
                rate, samples = data
                if rate != args.sample_frequency:
                    raise ValueError(f"{key}: expected {args.sample_frequency:g} Hz, got {rate}")
                data = extractor.compute(samples)
            if process:
                data = processor.process(data)
            write(key, data)
            done += 1
    return 0 if done else 1


@_command
def compute_kaldi_pitch_feats():
    return _pitch("compute-kaldi-pitch-feats", extract=True, process=False)


@_command
def process_kaldi_pitch_feats():
    return _pitch("process-kaldi-pitch-feats", extract=False, process=True)


@_command
def compute_and_process_kaldi_pitch_feats():
    return _pitch("compute-and-process-kaldi-pitch-feats", extract=True, process=True)
