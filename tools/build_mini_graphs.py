"""Compile word-search graphs with the pinned mkgraph.sh and installed Rust tools."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from run_mini_librispeech import rust_entry_points

MKGRAPH_SHA256 = "2181869df3e3f0eff9452d02779b5f6737b34ab33ee29d31849533eff1e076d6"
GRAPH_TOOLS = (
    "arpa2fst", "tree-info", "am-info", "fsttablecompose", "fstdeterminizestar",
    "fstminimizeencoded", "fstpushspecial", "fstisstochastic", "fstcomposecontext",
    "fstarcsort", "make-h-transducer", "fstrmsymbols", "fstrmepslocal",
    "add-self-loops", "fstconvert",
)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def build(args):
    upstream, base, work, arpa, lexicon = [p.resolve() for p in
        (args.kaldi_root, args.language, args.work, args.arpa, args.lexicon)]
    script = upstream / "egs/wsj/s5/utils/mkgraph.sh"
    if digest(script) != MKGRAPH_SHA256:
        raise ValueError("expected the pinned upstream mkgraph.sh")
    for obj in (base/"words.txt", base/"phones.txt", arpa, lexicon):
        if not obj.is_file():
            raise FileNotFoundError(obj)
    models = [p.resolve() for p in args.model]
    if len({p.name for p in models}) != len(models):
        raise ValueError("model directory names must be unique")
    for m in models:
        for name in ("tree","final.mdl"):
            if not (m/name).is_file():
                raise FileNotFoundError(m/name)
    folder = Path(sys.executable).absolute().parent
    version, entries = rust_entry_points(folder)
    work.mkdir(parents=True, exist_ok=False)
    bins, lang = work/"bin", work/"lang"
    bins.mkdir()
    lang.mkdir()
    trace = work/"commands.log"
    for name in GRAPH_TOOLS:
        mod, fn = entries[name].split(":")
        if not mod.startswith("kaldi_rust.") or not all(x.isidentifier() for x in [*mod.split("."), fn]):
            raise ValueError(f"invalid wheel entry point for {name}")
        code = f"import sys; from {mod} import {fn}; sys.exit({fn}())"
        cmd = bins/name
        cmd.write_text("#!/bin/sh\n" + f"echo {shlex.quote(name)} >> {shlex.quote(str(trace))}\n"
                       + shlex.join(["exec", str(folder/"python"), "-I", "-c", code]) + ' "$@"\n')
        cmd.chmod(0o755)
    for name in ("words.txt","phones.txt","phones","oov.int","oov.txt","topo"):
        (lang/name).symlink_to(base/name)
    (lang/"L_disambig.fst").symlink_to(lexicon)
    # No native Kaldi or OpenFst binary directory is inherited. The remaining
    # commands in mkgraph.sh are standard shell, file, and text utilities.
    env = {**os.environ, "PATH": os.pathsep.join([str(bins),os.defpath]), "LC_ALL":"C"}
    opener = gzip.open if arpa.suffix == ".gz" else open
    with (work/"grammar.log").open("w") as log, opener(arpa, "rb") as src:
        cmd = ["arpa2fst","--disambig-symbol=#0",f"--read-symbol-table={lang}/words.txt","-",lang/"G.fst"]
        with subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.PIPE,
                              stdout=log, stderr=subprocess.STDOUT) as proc:
            with proc.stdin as dest:
                shutil.copyfileobj(src,dest)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
    receipt = {"backend":"kaldi-rust","wheel":version,"script_sha256":MKGRAPH_SHA256,
               "inputs":{str(p):digest(p) for p in (arpa,lexicon,lang/"words.txt",lang/"G.fst")},
               "graphs":{}}
    for model in models:
        exp = work/model.name
        exp.mkdir()
        for name in ("final.mdl","tree","final.mat","final.alimdl"):
            if (model/name).is_file():
                (exp/name).symlink_to(model/name)
        graph = exp/"graph_tgsmall"
        t = time.monotonic()
        with (exp/"mkgraph.log").open("w") as log:
            opts = [] if args.self_loop_scale is None else ["--self-loop-scale", str(args.self_loop_scale)]
            subprocess.run(["bash",script,*opts,lang,exp,graph], cwd=work, env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        path = graph/"HCLG.fst"
        with path.open("rb") as fst:
            if b"const" not in fst.read(24):
                raise ValueError("expected a constant OpenFst decoding graph")
        pdfs = int((graph/"num_pdfs").read_text())
        if pdfs <= 0 or digest(graph/"words.txt") != receipt["inputs"][str(lang/"words.txt")]:
            raise ValueError("incomplete graph metadata")
        receipt["graphs"][model.name] = {"HCLG_sha256":digest(path),"HCLG_bytes":path.stat().st_size,
                                         "model_sha256":digest(model/"final.mdl"),"tree_sha256":digest(model/"tree"),
                                         "num_pdfs":pdfs,"elapsed_seconds":round(time.monotonic()-t,2)}
        receipt["commands"] = sorted(set(trace.read_text().splitlines()))
        (work/"result.json").write_text(json.dumps(receipt,indent=2)+"\n")
    if set(receipt["commands"]) != set(GRAPH_TOOLS):
        raise ValueError("graph build did not invoke every expected wheel command")
    print(json.dumps(receipt,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kaldi-root", type=Path, required=True)
    p.add_argument("--language", type=Path, required=True, help="symbol tables and phone metadata")
    p.add_argument("--lexicon", type=Path, required=True, help="Rust-compiled L_disambig.fst")
    p.add_argument("--arpa", type=Path, required=True, help="source trigram ARPA, optionally gzipped")
    p.add_argument("--model", type=Path, action="append", required=True, help="Rust-trained experiment")
    p.add_argument("--self-loop-scale", type=float, help="use 1.0 for a chain decoding graph")
    p.add_argument("--work", type=Path, required=True, help="new directory without cached graphs")
    build(p.parse_args())
