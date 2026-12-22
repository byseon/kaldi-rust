"""Run Rust alignment commands alongside the official mfa executable."""
import argparse
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="rust-mfa", description=__doc__)
    from importlib.metadata import version
    parser.add_argument("--version", action="version", version=f"rust-mfa {version('kaldi-rust')}")
    parser.add_argument("command", choices=("align", "align-one", "multilingual"),
                        help="align a corpus, one recording, or a language-tagged transcript")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    if not args:
        parser.print_help()
        return 0
    options = parser.parse_args(args)
    if options.command == "align":
        from .mfa_corpus_cli import main as run
    elif options.command == "align-one":
        from .mfa_align import main as run
    else:
        from .multilingual_align import main as run
    return run(options.arguments)


if __name__ == "__main__":
    main()
