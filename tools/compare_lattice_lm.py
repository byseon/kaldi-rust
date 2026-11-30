"""Compare the complete Rust mode-4 LM rescore against an upstream Mini LibriSpeech decode."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from kaldi_rust import _native
from kaldi_rust.lattice_cli import _determinize, iter_lattices


def archive(path):
    return iter_lattices(f"ark:gunzip -c '{path}'|")


def rescoring_lexicon(lang, phi):
    text = _native.fst_print((lang/"L_disambig.fst").read_bytes(), "", "", "", True, False,
                             False, "", "\t", "", "")
    filtered = subprocess.check_output(["awk", f"$4 != {phi}"], input=text)
    graph = _native.fst_compile(filtered.decode(), "", "", "", False, False, False, False)
    det = _native.fst_determinize_star(graph, False, 1./1024, -1)
    ids = set(map(int, (lang/"phones/disambig.int").read_bytes().split()))
    return _native.fst_remove_symbols(det, ids, False, False, None)


def check_old_lm(lang, am, native_bin, scales):
    source = lang.parent/"lang_test_tgsmall/G.fst"
    projected = _native.fst_project(source.read_bytes(), True)
    ref = subprocess.check_output([native_bin/"fstproject", "--project_type=output", source])
    if ref[66:] != projected[66:]:
        raise ValueError("Rust and native projected LM differ")
    scorer = _native._LatticeComposeFst(projected)
    count = 0
    misses = []
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d/"G.fst").write_bytes(projected)
        for path in sorted((am/"decode_tgsmall_dev_clean_2").glob("lat.*.gz")):
            spec = f"ark:gunzip -c '{path}'|"
            output = "ark:" + str(d/"reference.ark")
            subprocess.run([native_bin/"lattice-lmrescore", "--lm-scale=-1", spec, d/"G.fst", output],
                           check=True)
            expected = dict(iter_lattices(output))
            for key, lat in iter_lattices(spec):
                observed = scorer.lm_rescore(lat, -1.)
                reference = expected.pop(key)
                for scale in scales:
                    if observed.best_path(scale) != reference.best_path(scale):
                        misses.append((key, scale))
                count += 1
            if expected:
                raise ValueError("old-LM rescoring missed reference utterances")
    return {"utterances": count, "comparisons": count*len(scales), "mismatches": misses}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("recipe", type=Path)
    p.add_argument("ldet", nargs="?", type=Path, help="read a prepared determinized lexicon instead of building it")
    p.add_argument("--save-lexicon", type=Path)
    p.add_argument("--reference-bin", type=Path, help="also compare old-LM subtraction to native Kaldi")
    a = p.parse_args()
    am = a.recipe/"exp/tri3b"
    lang = a.recipe/"data/lang_test_tgmed"
    phi = next(int(line.split()[1]) for line in (lang/"words.txt").read_text().splitlines()
               if line.startswith("#0 "))
    model = _native._LatticeTransitions((am/"final.mdl").read_bytes(), 1., .1)
    lex = a.ldet.read_bytes() if a.ldet else rescoring_lexicon(lang, phi)
    if a.save_lexicon:
        a.save_lexicon.write_bytes(lex)
    lexicon = _native._LatticeComposeFst(lex)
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
    report = {"utterances": total, "frames": frames, "scales": scales,
              "comparisons": total * len(scales), "mismatches": mismatches}
    if a.reference_bin:
        report["old_lm_subtraction"] = check_old_lm(lang, am, a.reference_bin, scales)
    print(json.dumps(report, indent=2))
    return bool(mismatches or report.get("old_lm_subtraction", {}).get("mismatches"))


if __name__ == "__main__":
    raise SystemExit(main())
