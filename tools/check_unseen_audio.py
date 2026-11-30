"""Compare two frozen triphone decoding graphs on an entire LibriSpeech evaluation split."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile

from kaldi_rust import _native, add_deltas, apply_cmvn, word_errors
from kaldi_rust.feature_cli import _Locations, iter_matrices
from decode_mini_gmm import digest, keyed_file

SPLITS = {
    "dev-other": ("c8d0bcc9cca99d4f8b62fcc847357931", 2864),
    "test-clean": ("32fa31d27d2e1cad72775fee3f4849a9", 2620),
    "test-other": ("fb5a50374b501bb3bac4815ee91d3135", 2939),
}


def prepare_data(archive, work, split, exclude_data):
    checksum, expected_count = SPLITS[split]
    if digest(archive, "md5") != checksum:
        raise ValueError(f"archive checksum differs from OpenSLR 12 for {split}")
    work.mkdir(parents=True, exist_ok=False)
    audio = work / "audio"
    audio.mkdir()
    refs = {}
    wavs = {}
    pattern = re.compile(rf"LibriSpeech/{split}/(\d+)/(\d+)/(\d+-\d+-\d+)\.flac")
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            match = pattern.fullmatch(entry.name)
            if match and entry.isfile():
                key = match[3]
                if key in wavs or not key.startswith(f"{match[1]}-{match[2]}-"):
                    raise ValueError(f"unexpected recording ID {key}")
                dest = audio / (key + ".flac")
                with tar.extractfile(entry) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output)
                wavs[key] = dest
            elif entry.isfile() and entry.name.endswith(".trans.txt"):
                with tar.extractfile(entry) as source:
                    for row in source:
                        key, words = row.decode().strip().split(" ", 1)
                        if key in refs:
                            raise ValueError(f"duplicate reference {key}")
                        refs[key] = words
    if len(wavs) != expected_count or wavs.keys() != refs.keys():
        raise ValueError(f"expected the complete {split} split")
    speakers = {key.split("-")[0] for key in wavs}
    excluded = {}
    for data in exclude_data:
        manifest = data / "wav.scp"
        prior = {key.removeprefix("lbi-") for key in keyed_file(manifest if manifest.is_file() else data / "text")}
        if prior & wavs.keys() or {key.split("-")[0] for key in prior} & speakers:
            raise ValueError(f"recording or speaker overlap with {data}")
        excluded[str(data)] = len(prior)
    members = defaultdict(list)
    with (work / "wav.scp").open("w") as script:
        for key, path in sorted(wavs.items()):
            members[key.rsplit("-", 1)[0]].append(key)
            print(key, "flac -c -d -s", shlex.quote(str(path)), "|", file=script)
    (work / "spk2utt").write_text("".join(f"{s} {' '.join(ids)}\n" for s,ids in members.items()))
    (work / "text").write_text("".join(f"{k} {refs[k]}\n" for k in sorted(refs)))
    metadata = {"split": f"LibriSpeech {split}", "source_md5": checksum, "utterances": len(wavs),
                "speakers": len(speakers), "excluded_training_and_development_data": excluded,
                "overlapping_speakers": 0, "overlapping_utterances": 0}
    (work / "data.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata, refs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--split", choices=SPLITS, default="test-clean")
    p.add_argument("--prepare-only", action="store_true",
                   help="write validated wav.scp, spk2utt and text for both independent recognizers")
    p.add_argument("--model", type=Path)
    p.add_argument("--rust-graph", type=Path)
    p.add_argument("--reference-graph", type=Path)
    p.add_argument("--exclude-data", type=Path, action="append", required=True)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    if not args.prepare_only and not all((args.model, args.rust_graph, args.reference_graph)):
        p.error("graph comparison requires --model, --rust-graph and --reference-graph")
    work = args.work.resolve()
    metadata, refs = prepare_data(args.archive, work, args.split, args.exclude_data)
    if args.prepare_only:
        return
    bins = Path(sys.executable).absolute().parent
    with (work / "features.log").open("w") as log:
        with subprocess.Popen([bins/"compute-mfcc-feats", "--use-energy=false", "--dither=0",
                               f"scp:{work}/wav.scp","ark:-"], stdout=subprocess.PIPE, stderr=log) as proc:
            with proc.stdout as source:
                subprocess.run([bins/"copy-feats", "--compress=true", "ark:-", f"ark,scp:{work}/features.ark,{work}/features.scp"],
                               stdin=source, stderr=log, check=True)
            if proc.wait():
                raise RuntimeError("MFCC extraction failed")
        subprocess.run([bins/"compute-cmvn-stats", f"--spk2utt=ark:{work}/spk2utt", f"scp:{work}/features.scp",
                        f"ark:{work}/cmvn.ark"], stderr=log, check=True)
    model = args.model.read_bytes()
    graph_files = [args.reference_graph, args.rust_graph]
    vocabulary = [g.with_name("words.txt") for g in graph_files]
    if digest(vocabulary[0]) != digest(vocabulary[1]):
        raise ValueError("word symbols differ")
    words = {int(i):w for w,i in (row.split() for row in vocabulary[0].read_text().splitlines())}
    decoders = [_native._GmmDecoder(model, g.read_bytes()) for g in graph_files]
    features = keyed_file(work/"features.scp")
    if features.keys() != refs.keys():
        raise ValueError("feature extraction omitted test utterances")
    stats = dict(iter_matrices(f"ark:{work}/cmvn.ark"))

    def decode(item):
        key, location = item
        with closing(_Locations()) as locations:
            frames = _native._decode_feature_matrix(locations.get(location))
        matrix = add_deltas(apply_cmvn(frames, stats[key.rsplit("-",1)[0]]))
        encoded = _native._encode_feature_matrix(matrix,False,False,1)
        paths = [decoder.decode(encoded, .1, 10., 20, 2000, .5, True) for decoder in decoders]
        if any(path is None or len(path[1]) != len(frames) for path in paths):
            raise ValueError(f"missing path for {key}")
        return key, len(frames), paths

    sums = {name: {"word_errors":0,"partial_paths":0} for name in ("reference","rust")}
    frames = tokens = equal_words = equal_transitions = 0
    with (work/"utterances.jsonl").open("w") as out, ThreadPoolExecutor(args.jobs) as pool:
        for i,(key,length,paths) in enumerate(pool.map(decode,features.items()),1):
            # Only this scoring step reads the reference words.
            reference = refs[key].split()
            hyp = []
            for name, (word_ids, alignment, final) in zip(sums, paths):
                transcript = [words[w] for w in word_ids if words[w] != "<UNK>"]
                hyp.append(transcript)
                sums[name]["word_errors"] += sum(word_errors(reference,transcript))
                sums[name]["partial_paths"] += int(not final)
            tokens += len(reference)
            frames += length
            equal_words += paths[0][0] == paths[1][0]
            equal_transitions += paths[0][1] == paths[1][1]
            print(json.dumps({"utterance":key, "reference_graph":hyp[0], "rust_graph":hyp[1],
                              "transition_ids_identical":paths[0][1]==paths[1][1]}),file=out)
            if i % 250 == 0:
                print(f"{i}/{len(features)}",flush=True)
    report = {**metadata, "reference_words":tokens,
              "frames":frames,"identical_word_id_sequences":equal_words,"identical_transition_sequences":equal_transitions,
              "feature_dither":0,"acoustic_scale":.1,"beam":10.,"minimum_active":20,"maximum_active":2000,
              "model_sha256":digest(args.model),"reference_graph_sha256":digest(graph_files[0]),
              "rust_graph_sha256":digest(graph_files[1]),"results":sums}
    for result in sums.values():
        result["wer"] = 100 * result["word_errors"] / tokens
    (work/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
