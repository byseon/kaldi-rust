"""Kaldi lattice composition, phone relabeling, and transition/LM rescoring."""
import argparse
from . import _native
from .align_cli import _graphs, _writer
from .fst_cli import _read
from .lattice_cli import encode_lattice, iter_lattices


def _apply(source, output, operation):
    done = 0
    with _writer(output) as (write, text):
        for key, lat in iter_lattices(source):
            result = operation(key, lat)
            if result is not None:
                write(key, encode_lattice(result, text))
                done += 1
    return 0 if done else 1


def lattice_to_phone_lattice():
    p = argparse.ArgumentParser(prog="lattice-to-phone-lattice", allow_abbrev=False)
    p.add_argument("--replace-words", choices=("true", "false"), default="true")
    p.add_argument("model")
    p.add_argument("input")
    p.add_argument("output")
    a = p.parse_args()
    model = _native._LatticeTransitions(_read(a.model))
    return _apply(a.input, a.output, lambda _, lat: model.phones(lat, a.replace_words == "true"))


def lattice_add_trans_probs():
    p = argparse.ArgumentParser(prog="lattice-add-trans-probs", allow_abbrev=False)
    p.add_argument("--self-loop-scale", type=float, default=1.)
    p.add_argument("--transition-scale", type=float, default=1.)
    p.add_argument("model")
    p.add_argument("input")
    p.add_argument("output")
    a = p.parse_args()
    model = _native._LatticeTransitions(_read(a.model), a.transition_scale, a.self_loop_scale)
    return _apply(a.input, a.output, lambda _, lat: model.add_probs(lat))


def lattice_compose():
    p = argparse.ArgumentParser(prog="lattice-compose", allow_abbrev=False)
    p.add_argument("--phi-label", type=int, default=-1)
    p.add_argument("--rho-label", type=int, default=-1)
    p.add_argument("--write-compact", choices=("true", "false"), default="true")
    p.add_argument("--num-states-cache", type=int, default=50000)
    p.add_argument("--compose-with-fst", type=str.lower, choices=("true", "false", "auto"), default="auto")
    p.add_argument("input")
    p.add_argument("right")
    p.add_argument("output")
    a = p.parse_args()
    table = a.right.partition(":")[0].partition(",")[0] in ("scp", "ark")
    compact = a.write_compact == "true"
    if not table:
        if a.compose_with_fst == "false":
            p.error("a right-hand lattice requires an archive specifier")
        fst = _native._LatticeComposeFst(_read(a.right), a.phi_label, a.rho_label)
        return _apply(a.input, a.output, lambda _, lat: fst.compose(lat, compact))
    if a.compose_with_fst == "true":
        def load(fst):
            return _native._LatticeComposeFst(fst, a.phi_label, a.rho_label)
        right = dict(_graphs(a.right))
    else:
        def load(lat):
            return _native._LatticeComposeFst.from_lattice(lat, a.phi_label, a.rho_label)
        right = dict(iter_lattices(a.right))
    return _apply(a.input, a.output, lambda key, lat: load(right[key]).compose(lat, compact) if key in right else None)


def lattice_lmrescore():
    p = argparse.ArgumentParser(prog="lattice-lmrescore", allow_abbrev=False)
    p.add_argument("--lm-scale", type=float, default=1.)
    p.add_argument("--num-states-cache", type=int, default=50000)
    p.add_argument("input")
    p.add_argument("lm")
    p.add_argument("output")
    a = p.parse_args()
    fst = _native._LatticeComposeFst(_read(a.lm))
    return _apply(a.input, a.output, lambda _, lat: fst.lm_rescore(lat, a.lm_scale))
