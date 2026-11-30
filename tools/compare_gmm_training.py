"""Validate one Rust acoustic EM update against Kaldi on the mini-LibriSpeech monophone recipe."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from kaldi_rust import read_gmm_pdfs, write_gmm_pdfs


def read_frames(archive, offset):
    """Read one little-endian FM matrix at an offset written by add-deltas."""
    archive.seek(int(offset))
    marker, tag1, rows, tag2, cols = struct.unpack("<5sBiBi", archive.read(15))
    if marker != b"\0BFM " or (tag1, tag2) != (4, 4) or rows <= 0 or cols <= 0:
        raise ValueError("invalid feature archive header")
    return struct.iter_unpack(f"<{cols}f", archive.read(rows * cols * 4))


def compare(recipe, output_model):
    model_dir = recipe / "exp/mono"
    data = recipe / "data/train_500short"
    initial = model_dir / "final.mdl"
    jobs = int((model_dir / "num_jobs").read_text())
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)

        def run(*args):
            result = subprocess.run(args, cwd=work, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"{args[0]} failed\n{result.stderr}")

        with (work / "ali.ark").open("wb") as output:
            for job in range(1, jobs + 1):
                with gzip.open(model_dir / f"ali.{job}.gz", "rb") as alignments:
                    shutil.copyfileobj(alignments, output)
        run("ali-to-pdf", initial, "ark:ali.ark", "ark,t:pdfs.txt")
        run("apply-cmvn", f"--utt2spk=ark:{data}/utt2spk", f"scp:{data}/cmvn.scp",
            f"scp:{data}/feats.scp", "ark:cmvn.ark")
        run("add-deltas", "ark:cmvn.ark", "ark,scp:frames.ark,frames.scp")
        run("gmm-acc-stats-ali", initial, "ark:frames.ark", "ark:ali.ark", "stats")
        run("gmm-est", "--binary=true", "--update-flags=mvw", "--min-variance=0.001",
            "--min-gaussian-occupancy=10", "--min-gaussian-weight=0.00001",
            "--remove-low-count-gaussians=true", initial, "stats", "native.mdl")
        pdfs = read_gmm_pdfs(initial)
        alignments = {}
        for line in (work / "pdfs.txt").read_text().splitlines():
            key, *ids = line.split()
            alignments[key] = list(map(int, ids))
        feature_index = (work / "frames.scp").read_text().splitlines()
        if len(feature_index) != len(alignments):
            raise ValueError("alignment and feature counts differ")
        totals = [pdf.accumulate([]) for pdf in pdfs]
        frame_count = 0
        with (work / "frames.ark").open("rb") as archive:
            for line in feature_index:
                key, location = line.split()
                frame_pdf_ids = alignments.pop(key)
                frame_count += len(frame_pdf_ids)
                per_pdf = defaultdict(list)
                frames = read_frames(archive, location.rsplit(":", 1)[1])
                for pdf_id, frame in zip(frame_pdf_ids, frames, strict=True):
                    per_pdf[pdf_id].append(frame)
                for pdf_id, rows in per_pdf.items():
                    totals[pdf_id] = totals[pdf_id].merge(pdfs[pdf_id].accumulate(rows))
        rust_models = [pdf.estimate(stats) for pdf, stats in zip(pdfs, totals, strict=True)]
        reference = read_gmm_pdfs(work / "native.mdl")
        max_abs = {name: 0.0 for name in ("weights", "means", "variances")}
        max_rel = max_abs.copy()
        counts = {name: 0 for name in max_abs}
        for idx, (rust, native) in enumerate(zip(rust_models, reference, strict=True)):
            if len(rust.weights) != len(native.weights):
                raise AssertionError(f"component-count divergence for pdf {idx}")
            for name in counts:
                a, b = getattr(rust, name), getattr(native, name)
                if name != "weights":
                    a = (x for row in a for x in row)
                    b = (x for row in b for x in row)
                for x, y in zip(a, b, strict=True):
                    error = abs(x - y)
                    counts[name] += 1
                    max_abs[name] = max(max_abs[name], error)
                    max_rel[name] = max(max_rel[name], error / max(1.0, abs(y)))
        result = {
            "utterances": len(feature_index),
            "aligned_frames": frame_count,
            "pdfs": len(pdfs),
            "input_gaussians": sum(len(pdf.weights) for pdf in pdfs),
            "parameters_compared": counts,
            "maximum_absolute_error": max_abs,
            "maximum_error_divided_by_max_one_or_abs_reference": max_rel,
        }
        if max(max_rel.values()) > 0.0001:
            raise AssertionError(f"exceeded relative/absolute tolerance of 0.0001: {result}")
        if output_model is not None:
            # Preserve the transition model. Both estimators update only Gaussian parameters.
            write_gmm_pdfs(initial, output_model, rust_models)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="trained mini_librispeech/s5 directory")
    parser.add_argument("--output-model", type=Path, help="write the updated Rust pdfs in a Kaldi binary model")
    opts = parser.parse_args()
    print(json.dumps(compare(opts.recipe.resolve(), opts.output_model), indent=2))
