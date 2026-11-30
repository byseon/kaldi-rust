"""Compile ARPA language models from named files or standard input."""
import argparse
import sys

from . import _native


def arpa2fst():
    parser = argparse.ArgumentParser(prog="arpa2fst")
    parser.add_argument("--bos-symbol", default="<s>")
    parser.add_argument("--eos-symbol", default="</s>")
    parser.add_argument("--disambig-symbol", default="")
    parser.add_argument("--read-symbol-table", default="")
    parser.add_argument("--write-symbol-table", default="")
    parser.add_argument("--ilabel-sort", choices=("true", "false"), default="true")
    parser.add_argument("--keep-symbols", choices=("true", "false"), default="false")
    parser.add_argument("--max-arpa-warnings", type=int, default=30)
    parser.add_argument("input_arpa")
    parser.add_argument("output_fst", nargs="?", default="-")
    args = parser.parse_args()
    try:
        _native.arpa_to_fst(args.input_arpa, args.output_fst, args.read_symbol_table,
                            args.write_symbol_table, args.bos_symbol, args.eos_symbol,
                            args.disambig_symbol, args.ilabel_sort == "true",
                            args.keep_symbols == "true", args.max_arpa_warnings)
    except (OSError, ValueError) as exc:
        sys.exit(f"arpa2fst: {exc}")
