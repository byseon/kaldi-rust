"""Compare two independent wave-to-word GMM pipelines using the same acoustic model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    result = {}
    for line in path.read_text().splitlines():
        key, *values = line.split()
        if key in result:
            raise ValueError(f"duplicate key {key} in {path}")
        result[key] = values
    return result


def run_system(name, binary_dir, graph, args):
    work = args.output / name
    work.mkdir()
    wav = f"scp:{args.wav_scp}"
    feature_archive = f"ark:{work}/mfcc.ark"
    features = f"scp:{work}/compressed.scp"
    cmvn = f"ark:{work}/cmvn.ark"
    norm = f"ark:{work}/normalized.ark"
    deltas = f"ark:{work}/deltas.ark"
    commands = [
        ["compute-mfcc-feats", "--use-energy=false", "--dither=0", wav, feature_archive],
        ["copy-feats", "--compress=true", feature_archive,
         f"ark,scp:{work}/compressed.ark,{work}/compressed.scp"],
        ["compute-cmvn-stats", f"--spk2utt=ark:{args.spk2utt}", features, cmvn],
        ["apply-cmvn", f"--utt2spk=ark:{args.output}/utt2spk", cmvn, features, norm],
        ["add-deltas", norm, deltas],
        ["gmm-decode-faster", "--beam=10", "--acoustic-scale=0.1", "--max-active=2000",
         "--min-active=20", "--beam-delta=0.5", "--allow-partial=true",
         args.model, graph, deltas, f"ark,t:{work}/words", f"ark,t:{work}/alignments"],
    ]
    for command in commands:
        with (work / (command[0] + ".log")).open("w") as log:
            subprocess.run([binary_dir / command[0], *command[1:]], check=True, stderr=log)
    return {"graph_sha256": digest(graph), "commands": [str(binary_dir / c[0]) for c in commands]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("wav-scp", "spk2utt", "model", "native-graph", "rust-graph",
                 "native-bin", "rust-bin", "output"):
        p.add_argument("--" + name, required=True, type=lambda s: Path(s).absolute())
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    keys = set(rows(args.wav_scp))
    by_utt = {}
    for spk, members in rows(args.spk2utt).items():
        for utt in members:
            if utt in by_utt:
                raise ValueError(f"duplicate speaker assignment for {utt}")
            by_utt[utt] = spk
    if not keys or keys != by_utt.keys():
        raise ValueError("wav.scp and spk2utt must cover the same utterances")
    (args.output / "utt2spk").write_text("".join(f"{u} {by_utt[u]}\n" for u in sorted(keys)))
    if digest(args.rust_graph.with_name("words.txt")) != digest(args.native_graph.with_name("words.txt")):
        raise ValueError("graph word symbol tables differ")
    report = {"utterances": len(keys), "model_sha256": digest(args.model)}
    with ThreadPoolExecutor(2) as pool:
        runs = {name: pool.submit(run_system, name, binaries, graph, args)
                for name, binaries, graph in (("native", args.native_bin, args.native_graph),
                                              ("rust", args.rust_bin, args.rust_graph))}
        for name, run in runs.items():
            report[name] = run.result()
    # Compare unfiltered integer word IDs and one transition ID per acoustic frame.
    for name in ("words", "alignments"):
        native, rust = (rows(args.output / system / name) for system in ("native", "rust"))
        if set(native) != keys or set(rust) != keys:
            raise ValueError(f"{name} outputs are missing utterances")
        changed = sorted(key for key in keys if native[key] != rust[key])
        report[name] = {"identical_utterances": len(keys) - len(changed), "different_utterances": changed}
        if name == "alignments":
            report[name]["native_frames"] = sum(map(len, native.values()))
            report[name]["rust_frames"] = sum(map(len, rust.values()))
            report[name]["different_frame_ids"] = sum(
                abs(len(native[k]) - len(rust[k])) + sum(a != b for a, b in zip(native[k], rust[k]))
                for k in changed
            )
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return int(bool(report["words"]["different_utterances"] or report["alignments"]["different_utterances"]))


if __name__ == "__main__":
    raise SystemExit(main())
