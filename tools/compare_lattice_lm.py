"""Compare the complete Rust mode-4 LM rescore against an upstream Mini LibriSpeech decode."""
import argparse
import json
from pathlib import Path
from kaldi_rust import _native
from kaldi_rust.lattice_cli import _determinize, iter_lattices


def archive(path):
    return iter_lattices(f"ark:gunzip -c '{path}'|")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("recipe", type=Path)
    p.add_argument("ldet", type=Path, help="determinized lexicon from steps/lmrescore.sh mode 4")
    a = p.parse_args()
    am = a.recipe/"exp/tri3b"
    lang = a.recipe/"data/lang_test_tgmed"
    phi = next(int(line.split()[1]) for line in (lang/"words.txt").read_text().splitlines()
               if line.startswith("#0 "))
    model = _native._LatticeTransitions((am/"final.mdl").read_bytes(), 1., .1)
    lexicon = _native._LatticeComposeFst(a.ldet.read_bytes())
    lm = _native._LatticeComposeFst((lang/"G.fst").read_bytes(), phi)
    total = frames = 0
    mismatches = []
    scales = (.05, .1, .5, 1.)
    for path in sorted((am/"decode_tgsmall_dev_clean_2").glob("lat.*.gz")):
        expected = dict(archive(am/"decode_tgmed_dev_clean_2"/path.name))
        for key, source in archive(path):
            zero = _native.lattice_rescale(source, [0., 0., 0., 1.], 0., True)
            phones = model.phones(zero, True)
            words = lexicon.compose(phones, True)
            det = _determinize(words, 10., 1., 1./1024, 50_000_000, unpruned=True)
            actual = model.add_probs(lm.compose(det, True))
            ref = expected.pop(key)
            for scale in scales:
                aw, at = actual.best_path(scale)
                ew, et = ref.best_path(scale)
                if aw != ew or at != et:
                    mismatches.append((key, scale, aw == ew, at == et))
            frames += len(et)
            total += 1
        if expected:
            raise ValueError("the Rust input was missing reference utterances")
    print(json.dumps({"utterances": total, "frames": frames, "scales": scales,
                      "comparisons": total * len(scales), "mismatches": mismatches}, indent=2))
    return bool(mismatches)


if __name__ == "__main__":
    raise SystemExit(main())
