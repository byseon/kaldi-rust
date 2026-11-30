"""Build static L_disambig.fst directly from a prepared pronunciation dictionary."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from kaldi_rust import build_lexicon_fst


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", type=Path, help="Mini LibriSpeech s5 directory")
    p.add_argument("output", type=Path)
    p.add_argument("--word-dependent", action="store_true", help="use the stage-7 silence probabilities")
    p.add_argument("--reference", type=Path, help="compare the resulting binary against this FST")
    p.add_argument("--native-bin", type=Path, help="also run the upstream scripts and binaries for comparison")
    args = p.parse_args()
    data = args.recipe / "data"
    suffix = "" if args.word_dependent else "_nosp"
    lang = data / f"lang{suffix}"
    prep = data / "local" / f"lang_tmp{suffix}"
    filename = "lexiconp_silprob_disambig.txt" if args.word_dependent else "lexiconp_disambig.txt"
    lexicon = prep / filename
    silprobs = data / "local/dict/silprob.txt" if args.word_dependent else None
    sil = (lang / "phones/optional_silence.txt").read_text().strip()
    disambig = "#" + (prep / "lex_ndisambig").read_text().strip()
    pfile, wfile = (lang / "phones" / name for name in ("wdisambig_phones.int", "wdisambig_words.int"))
    phone_ids = list(map(int, pfile.read_bytes().split()))
    word_ids = list(map(int, wfile.read_bytes().split()))
    result = build_lexicon_fst(lexicon, lang / "phones.txt", lang / "words.txt", silence_phone=sil,
                               silence_probability=0.5, silence_disambiguation=disambig,
                               silence_probabilities=silprobs, disambiguation_pairs=list(zip(phone_ids, word_ids, strict=True)))
    info = {"output": str(args.output), "lexicon": str(lexicon), "lexicon_sha256": sha(lexicon.read_bytes()),
            "bytes": len(result), "sha256": sha(result), "states": int.from_bytes(result[50:58], "little"),
            "implementation": "kaldi_rust.build_lexicon_fst"}
    if args.native_bin:
        native = args.native_bin
        utils = args.recipe / "utils/lang"
        source = ([utils / "make_lexicon_fst_silprob.py", f"--sil-phone={sil}", f"--sil-disambig={disambig}", lexicon, silprobs]
                  if args.word_dependent else
                  [utils / "make_lexicon_fst.py", "--sil-prob=0.5", f"--sil-phone={sil}", f"--sil-disambig={disambig}", lexicon])
        text = subprocess.check_output([sys.executable, *source])
        ref = subprocess.check_output([native / "fstcompile", f"--isymbols={lang}/phones.txt", f"--osymbols={lang}/words.txt",
                                       "--keep_isymbols=false", "--keep_osymbols=false"], input=text)
        ref = subprocess.check_output([native / "fstaddselfloops", pfile, wfile], input=ref)
        ref = subprocess.check_output([native / "fstarcsort", "--sort_type=olabel"], input=ref)
        info["native_pipeline_sha256"] = sha(ref)
        if ref != result:
            raise ValueError(f"lexicon differs from reference compiler: {info}")
    if args.reference:
        info.update(reference=str(args.reference), reference_sha256=sha(args.reference.read_bytes()))
        if info["reference_sha256"] != info["sha256"]:
            raise ValueError(f"lexicon differs from {args.reference}: {info}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(result)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
