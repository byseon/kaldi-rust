#!/usr/bin/env python3
"""Evaluate a Rust-trained basic chain TDNN on a prepared mini LibriSpeech data directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path

from kaldi_rust import _native, word_errors
from kaldi_rust.feature_cli import _Locations, iter_matrices
from decode_mini_gmm import keyed_file, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "raw", "transition-model", "graph-dir", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--acoustic-scale", type=float, default=1.)
    args = parser.parse_args()
    if args.jobs < 1 or args.acoustic_scale <= 0:
        parser.error("jobs and acoustic scale must be positive")
    graph = args.graph_dir / "HCLG.fst"
    net = _native.ChainTdnn.load(args.raw)
    decoder = _native._MappedLatticeDecoder(args.transition_model.read_bytes(), graph.read_bytes(), net.num_pdfs)
    symbols = {int(index): word for word, index in
               (line.split() for line in (args.graph_dir / "words.txt").read_text().splitlines())}
    features = keyed_file(args.data / "feats.scp")
    speakers = keyed_file(args.data / "utt2spk")
    stats = dict(iter_matrices(f"scp:{args.data}/cmvn.scp"))
    args.output.mkdir(parents=True, exist_ok=False)

    def decode(item):
        key, location = item
        with closing(_Locations()) as reader:
            frames = _native._decode_feature_matrix(reader.get(location))
        normalized = _native.apply_cmvn(frames, stats[speakers[key]], norm_vars=True)
        matrix = _native._encode_feature_matrix(normalized, False, False, 1)
        scores = net._decode_scores(matrix, 1, 50, [])
        best = decoder.decode_scores(scores, args.acoustic_scale, 10., 20, 2000, .5, True)
        if best is None:
            return key, [], len(frames), "failed"
        words, transitions, final = best
        if len(transitions) != len(frames):
            raise ValueError(f"frame count mismatch for {key}")
        return key, [symbols[w] for w in words], len(frames), "final" if final else "partial"

    hypotheses = {}
    counts = {"partial": 0, "final": 0, "failed": 0}
    frames = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool, (args.output / "hypotheses.txt").open("w") as out:
        for key, words, length, status in pool.map(decode, features.items()):
            hypotheses[key] = words
            print(key, *words, file=out)
            counts[status] += 1
            frames += length
            if len(hypotheses) % 100 == 0:
                print(f"Decoded {len(hypotheses)}/{len(features)}", flush=True)
    # The recognizer above never receives these transcripts.
    refs = keyed_file(args.data / "text")
    if refs.keys() != hypotheses.keys() or not refs:
        raise ValueError("references and hypotheses cover different utterances")
    ins = dels = subs = word_count = 0
    for key, ref in refs.items():
        reference = ref.split()
        i, d, s = word_errors(reference, hypotheses[key])
        ins += i
        dels += d
        subs += s
        word_count += len(reference)
    result = dict(utterances=len(refs), frames=frames, words=word_count, insertions=ins,
                  deletions=dels, substitutions=subs, wer=100*(ins+dels+subs)/word_count,
                  traces=counts, graph_sha256=digest(graph), network_sha256=digest(args.raw),
                  transition_sha256=digest(args.transition_model), acoustic_scale=args.acoustic_scale,
                  beam=10, min_active=20, max_active=2000, model="basic single-hidden-layer TDNN")
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
