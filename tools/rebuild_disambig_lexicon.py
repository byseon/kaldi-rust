"""Rebuild Mini LibriSpeech's no-pronprob L_disambig.fst from the prepared lexicon."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from kaldi_rust import _native


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("recipe", type=Path, help="Mini LibriSpeech s5 directory with stage 1 preparation")
    p.add_argument("output", type=Path)
    p.add_argument("--reference", type=Path, help="independent L_disambig.fst to compare")
    p.add_argument("--native-bin", type=Path, help="cross-check the unsorted and final OpenFst objects")
    args = p.parse_args()
    lang = args.recipe / "data/lang_nosp"
    prep = args.recipe / "data/local/lang_tmp_nosp"
    text = subprocess.check_output([
        sys.executable, args.recipe/"utils/lang/make_lexicon_fst.py", "--sil-prob=0.5",
        "--sil-phone=" + (lang/"phones/optional_silence.txt").read_text().strip(),
        "--sil-disambig=#" + (prep/"lex_ndisambig").read_text().strip(), prep/"lexiconp_disambig.txt"])
    table_args = [f"--isymbols={lang/'phones.txt'}", f"--osymbols={lang/'words.txt'}",
                  "--keep_isymbols=false", "--keep_osymbols=false"]
    compiled = _native.fst_compile(text.decode(), str(lang/"phones.txt"), str(lang/"words.txt"),
                                   "", False, False, False, False)
    pfile, wfile = (lang/"phones"/name for name in ("wdisambig_phones.int", "wdisambig_words.int"))
    ids = lambda p: list(map(int, p.read_bytes().split()))
    looped = _native.fst_add_self_loops(compiled, ids(pfile), ids(wfile))
    result = _native.fst_arc_sort(looped, False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(result)
    info = {"output": str(args.output), "lexicon": str(prep/"lexiconp_disambig.txt"),
            "lexicon_sha256": sha((prep/"lexiconp_disambig.txt").read_bytes()),
            "arc_text_rows": len(text.splitlines()), "bytes": len(result), "sha256": sha(result),
            "payload_sha256": sha(result[66:]), "states": int.from_bytes(result[50:58], "little"),
            "implementation": ["Rust fstcompile", "Rust fstaddselfloops", "Rust fstarcsort --sort_type=olabel"]}
    if args.native_bin:
        native = args.native_bin
        ref = subprocess.check_output([native/"fstcompile", *table_args], input=text)
        if ref[66:] != compiled[66:]:
            raise ValueError("compiled lexicon differs from native fstcompile")
        info["native_compiler_payload_identical"] = True
        ref = subprocess.check_output([native/"fstaddselfloops", pfile, wfile], input=ref)
        ref = subprocess.check_output([native/"fstarcsort", "--sort_type=olabel"], input=ref)
        info["native_pipeline_payload_identical"] = ref[66:] == result[66:]
        info["native_pipeline_sha256"] = sha(ref)
        if not info["native_pipeline_payload_identical"]:
            raise ValueError("sorted lexicon differs from native pipeline")
    if args.reference:
        reference = args.reference.read_bytes()
        info.update(reference=str(args.reference), reference_sha256=sha(reference),
                    reference_payload_identical=result[66:] == reference[66:])
        if not info["reference_payload_identical"]:
            raise ValueError(f"final lexicon differs from {args.reference}")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
