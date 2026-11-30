#!/usr/bin/env python3
"""Score a Mini LibriSpeech data directory using the installed kaldi-rust wheel.

Uses Rust MFCC and CMVN archives generated in stage 2. Supply the trained
model directory, including its matching HCLG and word symbols.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from kaldi_rust import _native, add_deltas, apply_cmvn, read_matrix, word_errors
from kaldi_rust.feature_cli import _Locations, iter_matrices


def keyed_file(path):
    values = {}
    for line in path.read_text().splitlines():
        key, value = line.split(maxsplit=1)
        if key in values:
            raise ValueError(f"duplicate key {key} in {path}")
        values[key] = value
    return values


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        sha = hashlib.new(algorithm)
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="stage-2 Rust data/dev_clean_2")
    p.add_argument("--model-dir", type=Path, required=True, help="trained Kaldi experiment directory")
    p.add_argument("--acoustic-model", choices=("tri3b-si", "tri2b", "tri1", "mono"), default="tri3b-si")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--compare-run", type=Path,
                   help="compare against an earlier run using the same model, data and decoder settings")
    p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    started = time.monotonic()
    data, model, dest = args.data.resolve(), args.model_dir.resolve(), args.output_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    features = keyed_file(data / "feats.scp")
    refs = keyed_file(data / "text")
    speakers = keyed_file(data / "utt2spk")
    stats = dict(iter_matrices(f"scp:{data}/cmvn.scp"))
    if set(features) != set(refs) or set(features) != set(speakers) or not refs:
        raise ValueError("feature, reference, and speaker keys must match exactly")
    graph = model / "graph_tgsmall/HCLG.fst"
    deltas = args.acoustic_model in {"mono", "tri1"}
    acoustic = model / ("final.alimdl" if args.acoustic_model == "tri3b-si" else "final.mdl")
    transform = None if deltas else model / "final.mat"
    symbols = {int(index): word for word, index in
               (line.split() for line in (graph.parent / "words.txt").read_text().splitlines())}
    matrix = read_matrix(transform) if transform else None
    decoder = _native._GmmDecoder(acoustic.read_bytes(), graph.read_bytes())
    scale, beam, maximum = (0.1 if deltas else 0.083333), 10.0, 2000

    def recognize(item):
        key, location = item
        with closing(_Locations()) as reader:
            frames = _native._decode_feature_matrix(reader.get(location))
        normalized = apply_cmvn(frames, stats[speakers[key]])
        if matrix is None:
            projected = add_deltas(normalized)
        else:
            spliced = _native.splice_frames(normalized, 3, 3)
            projected = _native.transform_frames(spliced, matrix)
        obj = _native._encode_feature_matrix(projected, False, False, 1)
        best = decoder.decode(obj, scale, beam, 20, maximum, 0.5, True)
        if best is None:
            raise ValueError(f"no hypothesis for {key}")
        words, alignment, final = best
        if len(alignment) != len(frames):
            raise ValueError(f"alignment length differs from frame count for {key}")
        hypothesis = [symbols[i] for i in words if symbols[i] != "<UNK>"]
        reference = refs[key].split()
        errors = word_errors(reference, hypothesis)
        return key, hypothesis, errors, len(reference), len(alignment), int(not final)

    output = dest / "hypotheses.txt"
    partial = dest / "hypotheses.partial.txt"
    insertions = deletions = substitutions = words = frames = partial_count = 0
    with partial.open("w") as hyp, ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for index, result in enumerate(pool.map(recognize, features.items()), 1):
            key, tokens, edits, length, count, unfinished = result
            print(key, *tokens, file=hyp)
            insertions += edits[0]
            deletions += edits[1]
            substitutions += edits[2]
            words += length
            frames += count
            partial_count += unfinished
            if index % 100 == 0:
                hyp.flush()
                print(f"{index}/{len(features)} utterances", file=sys.stderr, flush=True)
    partial.replace(output)
    errors = insertions + deletions + substitutions
    report = {
        "wheel_version": importlib.metadata.version("kaldi-rust"),
        "data": str(data), "model_dir": str(model),
        "acoustic_model": args.acoustic_model,
        "sha256": {path.name: digest(path) for path in [acoustic, transform, graph] if path},
        "acoustic_scale": scale, "beam": beam, "max_active": maximum, "min_active": 20,
        "feature_transform": "deltas" if deltas else "splice [-3,3] and LDA",
        "jobs": args.jobs, "partial_tracebacks": partial_count,
        "utterances": len(features), "frames": frames, "words": words,
        "insertions": insertions, "deletions": deletions, "substitutions": substitutions,
        "errors": errors, "wer": 100.0 * errors / words,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    if args.compare_run:
        baseline = json.loads((args.compare_run/"summary.json").read_text())
        for field in ("data", "acoustic_model", "acoustic_scale", "beam", "max_active", "min_active",
                      "feature_transform", "utterances", "frames", "words"):
            if report[field] != baseline[field]:
                raise ValueError(f"cannot compare decoding runs with different {field}")
        for name, sha in report["sha256"].items():
            if name != "HCLG.fst" and baseline["sha256"].get(name) != sha:
                raise ValueError(f"cannot compare decoding runs with different {name}")
        def transcripts(path):
            items = {}
            for line in path.read_text().splitlines():
                key, *words = line.split()
                if key in items:
                    raise ValueError(f"duplicate transcript: {key}")
                items[key] = words
            if items.keys() != refs.keys():
                raise ValueError(f"missing or extra hypothesis keys: {path}")
            return items
        earlier = transcripts(args.compare_run/"hypotheses.txt")
        latest = transcripts(output)
        changed = [key for key in earlier if earlier[key] != latest[key]]
        report["graph_comparison"] = {"baseline_graph_sha256": baseline["sha256"]["HCLG.fst"],
                                     "baseline_word_errors": baseline["errors"],
                                     "word_error_difference": errors-baseline["errors"],
                                     "identical_transcripts": len(refs)-len(changed),
                                     "changed_transcripts": len(changed)}
    (dest / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"%WER {report['wer']:.2f} [ {errors} / {words}, {insertions} ins, "
          f"{deletions} del, {substitutions} sub ]")


if __name__ == "__main__":
    main()
