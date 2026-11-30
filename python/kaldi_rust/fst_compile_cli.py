"""Compile OpenFst text transducers with optional symbol tables."""
import argparse
import sys
from . import _native
from .fst_cli import _io_args, _read, _write


def fstcompile():
    p = argparse.ArgumentParser(prog="fstcompile", allow_abbrev=False)
    p.add_argument("--arc_type", choices=("standard",), default="standard")
    p.add_argument("--fst_type", choices=("vector",), default="vector")
    for symbol in ("isymbols", "osymbols", "ssymbols"):
        p.add_argument(f"--{symbol}", default="")
    for flag in ("acceptor", "keep_isymbols", "keep_osymbols", "keep_state_numbering"):
        p.add_argument(f"--{flag}", nargs="?", const="true", default="false", choices=("true", "false"))
    _io_args(p)
    bools = {"--acceptor", "--keep_isymbols", "--keep_osymbols", "--keep_state_numbering"}
    args = p.parse_args([arg+"=true" if arg in bools else arg for arg in sys.argv[1:]])
    _write(args.output, _native.fst_compile(
        _read(args.input).decode("utf-8"), args.isymbols, args.osymbols, args.ssymbols,
        args.acceptor == "true", args.keep_state_numbering == "true",
        args.keep_isymbols == "true", args.keep_osymbols == "true"))


def fstproject():
    p = argparse.ArgumentParser(prog="fstproject", allow_abbrev=False)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--project_type", choices=("input", "output"), default="input")
    group.add_argument("--project_output", choices=("true", "false"))
    _io_args(p)
    a = p.parse_args([arg+"=true" if arg == "--project_output" else arg for arg in sys.argv[1:]])
    _write(a.output, _native.fst_project(_read(a.input), a.project_output == "true" or a.project_type == "output"))


def fstprint():
    p = argparse.ArgumentParser(prog="fstprint", allow_abbrev=False)
    flags = ("acceptor", "numeric", "show_weight_one")
    for name in flags:
        p.add_argument(f"--{name}", choices=("true", "false"), default="false")
    for name in ("isymbols", "osymbols", "ssymbols", "missing_symbol", "save_isymbols", "save_osymbols"):
        p.add_argument(f"--{name}", default="")
    p.add_argument("--fst_field_separator", default="\t")
    _io_args(p)
    a = p.parse_args([arg+"=true" if arg.removeprefix("--") in flags and arg.startswith("--") else arg
                      for arg in sys.argv[1:]])
    _write(a.output, _native.fst_print(_read(a.input), a.isymbols, a.osymbols, a.ssymbols,
                                      a.numeric == "true", a.acceptor == "true", a.show_weight_one == "true",
                                      a.missing_symbol, a.fst_field_separator, a.save_isymbols, a.save_osymbols))
