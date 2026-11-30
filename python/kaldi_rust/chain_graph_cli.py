"""Phone language models, chain denominator and normalization graph preparation."""
import argparse
from . import _native
from .cli import _input
from .feature_cli import _output
from .phone_cli import iter_alignments


def estimate_phone_lm():
    p = argparse.ArgumentParser(prog="chain-est-phone-lm")
    p.add_argument("--ngram-order", type=int, default=4)
    p.add_argument("--no-prune-ngram-order", type=int, default=3)
    p.add_argument("--num-extra-lm-states", type=int, default=1000)
    # Upstream registers --binary but always uses WriteFstKaldi for its output.
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("phones")
    p.add_argument("output")
    a = p.parse_args()
    fst = _native.chain_phone_lm([seq for _, seq in iter_alignments(a.phones)],
                                 a.ngram_order, a.no_prune_ngram_order, a.num_extra_lm_states)
    with _output(a.output) as out:
        out.write(fst)


def make_denominator():
    p = argparse.ArgumentParser(prog="chain-make-den-fst")
    for arg in ("tree", "model", "phone_lm", "denominator", "normalization"):
        p.add_argument(arg)
    a = p.parse_args()
    def read(name):
        with _input(name) as src:
            return src.read()
    model = read(a.model)
    den = _native.build_chain_den_fst(read(a.phone_lm), read(a.tree), model)
    norm = _native.chain_normalization_fst(den, _native.TransitionModel(model).info()[1])
    for name, graph in ((a.denominator, den), (a.normalization, norm)):
        with _output(name) as out:
            out.write(graph)
