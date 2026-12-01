"""MFA command line backed by the alignment worker packaged with kaldi-rust."""
import sys


def main(argv=None):
    from .mfa_runtime import activate
    try:
        activate()
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["align"]:
        from .mfa_corpus_cli import main as align
        return align(args[1:])
    from montreal_forced_aligner.command_line.mfa import mfa_cli
    return mfa_cli.main(args=args, prog_name="mfa")


if __name__ == "__main__":
    main()
