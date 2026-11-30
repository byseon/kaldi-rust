"""Compare a Rust alignment with gmm-align-compiled after the mini LibriSpeech mono stage.

Run with an installed kaldi_rust wheel. Pass the s5 recipe directory and the
reference bin directory, followed by one or more training utterance IDs.
Only this verification program needs the reference binaries.
"""
import argparse
import math
from pathlib import Path
import re
import subprocess
import tempfile

import kaldi_rust


def transition_table(text):
    """Read show-transitions for the monophone model, using Kaldi's scales 1 and 0.1."""
    pdfs, costs = [], []
    for state in re.split(r"(?=^Transition-state )", text, flags=re.M):
        if not state.startswith("Transition-state "):
            continue
        pdf = int(re.search(r" pdf = (\d+)", state).group(1))
        rows = re.findall(r"Transition-id = (\d+) p = (\S+) \[([^]]+)\]", state)
        # Kaldi derives this mass from the self-loop parameter in TransitionModel.
        self_mass = sum(float(p) for _, p, desc in rows if desc == "self-loop")
        log_leave = math.log1p(-self_mass)
        for tid, p, desc in rows:
            assert int(tid) == len(pdfs) + 1
            log_p = math.log(float(p))
            log_scaled = (0.1 * log_p if desc == "self-loop" else
                          (log_p - log_leave) + 0.1 * log_leave)
            pdfs.append(pdf)
            costs.append(-log_scaled)
    if not pdfs:
        raise ValueError("no transition IDs in native model")
    return pdfs, costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s5", type=Path)
    parser.add_argument("native_bin", type=Path)
    parser.add_argument("utterances", nargs="+")
    args = parser.parse_args()
    s5, native_bin = args.s5.resolve(), args.native_bin.resolve()
    data = s5 / "data/train_clean_5"
    lang = s5 / "data/lang_nosp"
    mono = s5 / "exp/mono"

    def run(command, *argv):
        return subprocess.run([native_bin / command, *argv], cwd=s5, check=True,
                              capture_output=True).stdout.decode()

    words = dict(line.split() for line in (lang / "words.txt").read_text().splitlines())
    unk = (lang / "oov.int").read_text().strip()
    text = dict(line.split(maxsplit=1) for line in (data / "text").read_text().splitlines())
    feats = dict(line.split(maxsplit=1) for line in (data / "feats.scp").read_text().splitlines())
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        mdl = work / "boost.mdl"
        silence = (lang / "phones/optional_silence.csl").read_text().strip()
        run("gmm-boost-silence", "--boost=1.25", silence, mono / "final.mdl", mdl)
        pdfs, costs = transition_table(run("show-transitions", mono / "phones.txt", mdl))
        run("gmm-copy", "--binary=false", mdl, work / "model.txt")
        mixtures = kaldi_rust.read_gmm_pdfs(work / "model.txt")
        for utt in args.utterances:
            (work / "words").write_text(utt + " " + " ".join(
                words.get(w, unk) for w in text[utt].split()) + "\n")
            (work / "feats.scp").write_text(utt + " " + feats[utt] + "\n")
            graph = f"ark:{work}/graph"
            run("compile-train-graphs", f"--read-disambig-syms={lang}/phones/disambig.int",
                mono / "tree", mdl, lang / "L.fst", f"ark:{work}/words", graph)
            fst = run("fstcopy", graph, "ark,t:-").strip()
            key, fst = fst.split(maxsplit=1)
            assert key == utt

            run("apply-cmvn", f"--utt2spk=ark:{data}/utt2spk", f"scp:{data}/cmvn.scp",
                f"scp:{work}/feats.scp", f"ark:{work}/cmvn")
            features = f"ark:{work}/deltas"
            run("add-deltas", f"ark:{work}/cmvn", features)
            key, matrix = (work / "deltas").read_bytes().split(b" ", 1)
            assert key.decode() == utt
            (work / "features.mat").write_bytes(matrix)
            frames = kaldi_rust.read_matrix(work / "features.mat")
            likes = list(zip(*(pdf.log_likelihoods(frames) for pdf in mixtures)))
            path, score = kaldi_rust.viterbi_align(fst, pdfs, likes, transition_costs=costs,
                                                  acoustic_scale=0.1, beam=10, retry_beam=40)

            reference = run("gmm-align-compiled", "--acoustic-scale=0.1",
                            "--transition-scale=1", "--self-loop-scale=0.1", "--beam=10",
                            "--retry-beam=40", mdl, graph, features, "ark,t:-", f"ark,t:{work}/score")
            key, alignment = reference.split(maxsplit=1)
            assert key == utt
            expected = list(map(int, alignment.split()))
            ref_score = float((work / "score").read_text().split()[1])
            equal = sum(a == b for a, b in zip(expected, path))
            print(f"{utt}  matched {equal}/{len(expected)} frames  Rust {score:.4f}  "
                  f"Kaldi {ref_score:.4f}", flush=True)
            if path != expected or not math.isclose(score, ref_score, rel_tol=1e-5, abs_tol=0.02):
                raise ValueError("alignment or score disagrees with native Kaldi")


if __name__ == "__main__":
    main()
