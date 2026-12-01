#!/usr/bin/env python3
"""Score the Rust chain2 decode with mini LibriSpeech's two stage-24 LM grids."""
import argparse
from contextlib import ExitStack
import gzip
from io import BytesIO
from importlib.metadata import version
import json
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
import time

from kaldi_rust import _native, word_errors
from kaldi_rust.lattice_cli import _read_lattice, iter_lattices
from train_chain2_cpu import checksum, save, transcript


GRID = [(weight, penalty) for penalty in (0., 0.5, 1.) for weight in range(7, 18)]


def rescored_text(lattice):
    """Write the compact ark,t record emitted by lmrescore_const_arpa.sh."""
    start, states = lattice.parts()
    def weight(graph, acoustic, alignment):
        if not graph and not acoustic and not alignment:
            return ""
        return f"\t{graph:.6g},{acoustic:.6g}," + "_".join(map(str, alignment))

    lines = [""]
    for state in [start, *(s for s in range(len(states)) if s != start)]:
        final, arcs = states[state]
        for dest, symbol, graph, acoustic, ali in arcs:
            lines.append(f"{state}\t{dest}\t{symbol}" + weight(graph, acoustic, ali))
        if final is not None:
            lines.append(str(state) + weight(*final))
    return ("\n".join(lines) + "\n\n").encode()


def check_decode_inputs(directory, words_digest, reference_digest):
    """Link production scores to the model, symbols and references used for decoding."""
    provenance = {}
    manifest = directory / "decode-inputs.json"
    if manifest.exists():
        inputs = json.loads(manifest.read_text())
        for name, expected in (("words.txt", words_digest), ("text", reference_digest)):
            digests = [value for key, value in inputs.items() if Path(key).name == name]
            if digests != [expected]:
                raise ValueError(f"decoder and scorer use different {name}")
        provenance[str(manifest)] = checksum(manifest)
    result = directory / "result.json"
    if result.exists():
        trained = json.loads(result.read_text())
        model = directory / "final.mdl"
        digest = checksum(model)
        if digest != trained["model_sha256"]:
            raise ValueError(f"acoustic model changed since the decode in {directory}")
        provenance[str(result)] = checksum(result)
        provenance[str(model)] = digest
    return provenance


def output_digests(root):
    result = {}
    for name in ("tgsmall", "tglarge"):
        directory = root / name
        paths = [directory / p for p in ("lat.1.gz", "num_jobs", "best.hyp")]
        for weight, penalty in GRID:
            paths.extend((directory / f"wer_{weight}_{penalty:.1f}",
                          directory / "scoring" / f"{weight}.{penalty:.1f}.tra"))
        for path in paths:
            if path.is_file():
                result[str(path.relative_to(root))] = checksum(path)
    return result


class WordErrorRate:
    def __init__(self):
        self.insertions = self.deletions = self.substitutions = 0
        self.words = self.sentences = self.wrong_sentences = 0

    def add(self, ref, hyp):
        ins, delete, sub = word_errors(ref, hyp)
        self.insertions += ins
        self.deletions += delete
        self.substitutions += sub
        self.words += len(ref)
        self.sentences += 1
        self.wrong_sentences += ref != hyp

    def result(self):
        errors = self.insertions + self.deletions + self.substitutions
        return dict(wer_percent=100 * errors / self.words, errors=errors, reference_words=self.words,
                    insertions=self.insertions, deletions=self.deletions, substitutions=self.substitutions,
                    sentences=self.sentences, wrong_sentences=self.wrong_sentences)

    def report(self):
        r = self.result()
        return (f"%WER {r['wer_percent']:.2f} [ {r['errors']} / {self.words}, "
                f"{self.insertions} ins, {self.deletions} del, {self.substitutions} sub ]\n"
                f"%SER {100 * self.wrong_sentences / self.sentences:.2f} [ {self.wrong_sentences} / {self.sentences} ]\n"
                f"Scored {self.sentences} sentences, 0 not present in hyp.\n")


class LatticeGrid:
    def __init__(self, directory, stack, text_archive=False):
        self.directory = directory
        self.text_archive = text_archive
        self.stats = {point: WordErrorRate() for point in GRID}
        directory.mkdir()
        self.archive = stack.enter_context(gzip.open(directory / "lat.1.gz", "wb", compresslevel=1))
        (directory / "num_jobs").write_text("1\n")
        details = directory / "scoring"
        details.mkdir()
        self.outputs = {p: stack.enter_context((details / f"{p[0]}.{p[1]:.1f}.tra").open("w")) for p in GRID}

    def score(self, key, lattice, reference, symbols):
        if self.text_archive:
            # The upstream tglarge archive rounds weights to six significant
            # digits. A few near-tied paths change after that round trip.
            record = rescored_text(lattice)
            lattice = _read_lattice(BytesIO(record))
        else:
            record = lattice.bytes()
        self.archive.write(key.encode() + b" " + record)
        for point in GRID:
            weight, penalty = point
            # local/score.sh uses lattice-scale --inv-acoustic-scale=LMWT,
            # lattice-add-penalty, then lattice-best-path at unit scales.
            scaled = _native.lattice_rescale(lattice, [1., 0., 0., 1. / weight], penalty, True)
            words, _ = scaled.best_path(1., 1.)
            hyp = [symbols[word] for word in words if symbols[word] != "<UNK>"]
            self.stats[point].add(reference, hyp)
            self.outputs[point].write(" ".join([key, *map(str, words)]) + "\n")

    def finish(self, symbols):
        rows = []
        for (weight, penalty), score in self.stats.items():
            r = dict(lm_weight=weight, word_insertion_penalty=penalty, **score.result())
            rows.append(r)
            (self.directory / f"wer_{weight}_{penalty:.1f}").write_text(score.report())
        # compare_wer.sh passes shell-expanded wer_* files to best_wer.sh,
        # which keeps the first minimum among the printed two-decimal WERs.
        best = min(rows, key=lambda r: (round(r["wer_percent"], 2),
                                        f"wer_{r['lm_weight']}_{r['word_insertion_penalty']:.1f}"))
        weight, penalty = best["lm_weight"], best["word_insertion_penalty"]
        path = self.directory / "scoring" / f"{weight}.{penalty:.1f}.tra"
        with (self.directory / "best.hyp").open("w") as f:
            for key, words in transcript(path).items():
                hyp = [symbols[int(i)] for i in words if symbols[int(i)] != "<UNK>"]
                print(key, *hyp, file=f)
        return {"best": best, "grid": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--decode-dir", type=Path, required=True, help="directory of dev.lat.gz and dev.words.int")
    parser.add_argument("--lattices", type=Path, help="override raw dev.lat.gz (decoder acoustic scale 1)")
    parser.add_argument("--direct-words", type=Path, help="override decoder one-best word ID table")
    parser.add_argument("--output", type=Path, help="default canonical-scoring in decode directory")
    args = parser.parse_args(argv)
    s5 = args.recipe.resolve()
    decode_dir = args.decode_dir.resolve()
    out = args.output.resolve() if args.output else decode_dir / "canonical-scoring"
    old_lang = s5 / "data/lang_test_tgsmall"
    new_lang = s5 / "data/lang_test_tglarge"
    old_words = old_lang / "words.txt"
    new_words = new_lang / "words.txt"
    if old_words.read_bytes() != new_words.read_bytes():
        raise ValueError("old and new LM vocabularies differ")
    raw = (args.lattices or decode_dir / "dev.lat.gz").resolve()
    one_best = (args.direct_words or decode_dir / "dev.words.int").resolve()
    ref = s5 / "data/dev_clean_2_hires/text"
    graph = old_lang / "G.fst"
    carpa = new_lang / "G.carpa"
    provenance = {str(p): checksum(p) for p in (raw, one_best, ref, graph, carpa, old_words)}
    if args.lattices is None and args.direct_words is None:
        provenance.update(check_decode_inputs(decode_dir, provenance[str(old_words)], provenance[str(ref)]))
    provenance["rust_extension_sha256"] = checksum(Path(_native.__file__))
    provenance["scoring_script_sha256"] = checksum(Path(__file__))
    out.mkdir(parents=True, exist_ok=True)
    report = out / "result.json"
    if report.exists():
        previous = json.loads(report.read_text())
        if previous.get("sha256") != provenance:
            raise ValueError(f"scoring inputs changed; use a different --output to retain the previous result at {report}")
        if previous.get("output_sha256") == output_digests(out):
            print(f"Verified scoring inputs and outputs for {report}")
            return
    symbols = {int(i): w for w, i in (row.split() for row in old_words.read_text().splitlines())}
    refs = transcript(ref)
    direct = transcript(one_best)
    if refs.keys() != direct.keys():
        raise ValueError("decoder hypotheses and development references cover different utterances")
    raw_wer = WordErrorRate()
    for key, words in direct.items():
        raw_wer.add(refs[key], [symbols[int(i)] for i in words])
    seen = set()
    start = time.monotonic()
    old_lm = _native._LatticeComposeFst(_native.fst_project(graph.read_bytes(), True))
    new_lm = _native.ConstArpaLm(str(carpa))
    with TemporaryDirectory(prefix=".scoring-", dir=out) as temporary:
        work = Path(temporary)
        with ExitStack() as stack:
            small = LatticeGrid(work / "tgsmall", stack)
            large = LatticeGrid(work / "tglarge", stack, text_archive=True)
            for key, raw_lat in iter_lattices("ark:gunzip -c " + shlex.quote(str(raw)) + " |"):
                if key not in refs or key in seen:
                    raise ValueError(f"missing reference or duplicate lattice for {key}")
                seen.add(key)
                ref_words = [word for word in refs[key] if word not in {"<NOISE>", "<SPOKEN_NOISE>"}]
                post_scaled = _native.lattice_rescale(raw_lat, [1., 0., 0., 10.], 0., True)
                small.score(key, post_scaled, ref_words, symbols)
                without_old = old_lm.lm_rescore(post_scaled, -1.)
                rescored = new_lm.rescore(without_old, 1.) if without_old is not None else None
                if rescored is None:
                    raise ValueError(f"LM rescoring lost all paths for {key}")
                large.score(key, rescored, ref_words, symbols)
                if len(seen) % 100 == 0:
                    print(f"Scored {len(seen)} of {len(refs)} utterances", flush=True)
        if seen != refs.keys():
            raise ValueError(f"missing {len(refs.keys() - seen)} development lattices")
        results = {name: grid.finish(symbols) for name, grid in (("tgsmall", small), ("tglarge", large))}
        for name in results:
            dest = out / name
            dest.mkdir(exist_ok=True)
            (dest / "scoring").mkdir(exist_ok=True)
            for f in (work / name).rglob("*"):
                if f.is_file():
                    f.replace(dest / f.relative_to(work / name))
    save(report, dict(sha256=provenance, output_sha256=output_digests(out),
                      wheel_version=version("kaldi-rust"), post_decode_acoustic_scale=10,
                      elapsed_seconds=time.monotonic()-start, direct=raw_wer.result(), **results))
    print(json.dumps({name: result["best"] for name, result in results.items()}, indent=2))


if __name__ == "__main__":
    main()
