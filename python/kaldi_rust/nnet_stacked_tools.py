"""Kaldi graph descriptors and model selection for the stacked CPU TDNN."""
import argparse
import io
import math
from pathlib import Path
import re
import sys

from . import ChainTdnn, _native
from .training_cli import _read, _write


_NAME = r"[A-Za-z_][A-Za-z0-9_.-]*"


def _descriptor(source, nodes):
    """Return the canonical descriptor, width, and acoustic time bounds."""
    compact = "".join(source.split())
    tokens = re.findall(_NAME + r"|-?\d+|[(),]", compact)
    if "".join(tokens) != compact:
        raise ValueError(f"invalid nnet3 descriptor {source}")
    pos = 0

    def take(expected=None):
        nonlocal pos
        if pos == len(tokens) or (expected is not None and tokens[pos] != expected):
            raise ValueError(f"invalid nnet3 descriptor {source}")
        word = tokens[pos]
        pos += 1
        return word

    def read():
        word = take()
        if word in nodes:
            return word, *nodes[word]
        take("(")
        if word == "Append":
            args = [read()]
            while pos < len(tokens) and tokens[pos] == ",":
                take(",")
                args.append(read())
            dim = sum(dim for _, dim, _, _ in args)
            lo = min((lo for _, _, lo, _ in args if lo is not None), default=None)
            hi = max((hi for _, _, _, hi in args if hi is not None), default=None)
            desc = ", ".join(arg[0] for arg in args)
        elif word == "Offset":
            arg, dim, lo, hi = read()
            take(",")
            offset = int(take())
            lo = None if lo is None else lo + offset
            hi = None if hi is None else hi + offset
            desc = f"{arg}, {offset}"
        elif word == "ReplaceIndex":
            arg, dim, _, _ = read()
            take(",")
            take("t")
            take(",")
            t = int(take())
            lo = hi = None
            desc = f"{arg}, t, {t}"
        else:
            raise ValueError(f"unknown node or descriptor {word}")
        take(")")
        return f"{word}({desc})", dim, lo, hi

    result = read()
    if pos != len(tokens):
        raise ValueError(f"trailing nnet3 descriptor {source}")
    return result


class StackedModel:
    def __init__(self, data):
        self.raw = _native._StackedRaw(data)

    def _set_learning_rate(self, rate):
        self.raw._set_learning_rate(rate)

    def _scale(self, scale):
        self.raw._scale(scale)

    def _add_model(self, other, weight):
        self.raw._add_model(other.raw, weight)

    def to_bytes(self, binary):
        return self.raw.to_bytes(binary)

    def _rename_node(self, old, new):
        lines = self.raw.config.splitlines()
        names = [re.match(r"\S+ name=(\S+) ", line)[1] for line in lines]
        if new in names:
            raise ValueError(f"duplicate node name {new}")
        if old not in names or not re.fullmatch(_NAME, new):
            raise ValueError(f"invalid rename from {old} to {new}")
        words = re.compile(r"(?<![A-Za-z0-9_.-])" + re.escape(old) + r"(?![A-Za-z0-9_.-])")
        for i, line in enumerate(lines):
            kind, name, rest = line.split(" ", 2)
            name = f"name={new}" if name == f"name={old}" else name
            prefix, has_input, desc = rest.partition("input=")
            if has_input:
                desc, objective, suffix = desc.partition(" objective=")
                rest = prefix + has_input + words.sub(new, desc) + objective + suffix
            lines[i] = f"{kind} {name} {rest}"
        self.raw.config = "\n".join(lines)

    def _info(self):
        parts = self.raw.component_info()
        dims = {name: (n, m) for name, n, m, _, _ in parts}
        nodes, outputs, lines = {}, {}, []
        for line in self.raw.config.splitlines():
            kind, name, fields = line.split(" ", 2)
            name = name.removeprefix("name=")
            if kind == "input-node":
                dim = int(fields.removeprefix("dim="))
                lo = hi = None if name == "ivector" else 0
                nodes[name] = dim, lo, hi
                lines.append(line)
                continue
            if kind == "component-node":
                comp, desc = fields.split(" input=", 1)
                comp = comp.removeprefix("component=")
                desc, width, lo, hi = _descriptor(desc, nodes)
                expected, dim = dims[comp]
                if width != expected:
                    raise ValueError(f"invalid input width of {name}")
                nodes[name] = dim, lo, hi
                lines.append(f"{kind} name={name} component={comp} input={desc} input-dim={width} output-dim={dim}")
            elif kind == "output-node":
                desc, _, objective = fields.removeprefix("input=").partition(" objective=")
                desc, dim, lo, hi = _descriptor(desc, nodes)
                outputs[name] = lo, hi
                lines.append(f"output-node name={name} input={desc} dim={dim} objective={objective or 'linear'}")
            else:
                raise ValueError(f"unsupported network node {kind}")
        report = []
        if "output" in outputs:
            lo, hi = outputs["output"]
            report.extend((f"left-context: {max(0, -(lo or 0))}", f"right-context: {max(0, hi or 0)}"))
        report.extend((f"num-parameters: {sum(c[3] for c in parts)}", "modulus: 1", *lines))
        report.extend(f"component name={name} type={info}" for name, _, _, _, info in parts)
        return "\n".join(report) + "\n"


def raw_model(data):
    stop = data.find(b"\n\n")
    if data.startswith(b"\0B") and stop >= 0:
        start = stop + len(b"\n\n<NumComponents> ")
        if data[start:start + 5] != b"\x04\x03\0\0\0":
            return StackedModel(data)
    try:
        return ChainTdnn.from_bytes(data)
    except ValueError:
        if not data.startswith(b"\0B"):
            raise
        return StackedModel(data)


def progress_main(argv=None):
    p = argparse.ArgumentParser(prog="nnet3-show-progress", allow_abbrev=False)
    p.add_argument("--use-gpu", choices=("no", "optional"), default="no")
    p.add_argument("old")
    p.add_argument("new")
    a = p.parse_args(argv)

    def read(path):
        data = _read(path)
        if not data.startswith(b"\0B"):
            data = ChainTdnn.from_bytes(data).to_bytes(True)
        return _native._StackedRaw(data)

    rows = read(a.old).progress(read(a.new))
    for i, label in enumerate(("Parameter differences per layer are",
                               "Norms of parameter matrices from <new-nnet-in> are",
                               "Relative parameter differences per layer are"), 1):
        values = " ".join(f"{row[0]}:{row[i]:.6g}" for row in rows)
        print(f"{label} [ {values} ]", file=sys.stderr)


def combine_main(argv=None):
    from .chain_examples import iter_chain_batches
    from .chain_train_cli import _language, _scp_batches
    from .chain_training import load_denominator
    from .cli import _input, _records, _specifier

    p = argparse.ArgumentParser(prog="nnet3-chain-combine2", allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("--use-gpu", choices=("no", "optional"), default="no")
    p.add_argument("--batchnorm-test-mode", choices=("true", "false"), default="false")
    p.add_argument("--dropout-test-mode", choices=("true", "false"), default="true")
    p.add_argument("--max-objective-evaluations", type=int, default=30)
    p.add_argument("--leaky-hmm-coefficient", type=float, default=1e-5)
    p.add_argument("--xent-regularize", type=float, default=0.)
    p.add_argument("--l2-regularize", type=float, default=0.)
    p.add_argument("--out-of-range-regularize", type=float, default=.01)
    p.add_argument("denominator", type=Path)
    p.add_argument("models", nargs="+")
    p.add_argument("examples")
    p.add_argument("output")
    a = p.parse_args(argv)
    if a.max_objective_evaluations < 1 or not 0 <= a.leaky_hmm_coefficient < 1:
        p.error("invalid evaluation count or leaky HMM coefficient")
    kind = a.examples.partition(":")[0].split(",")[0]
    source, _ = _specifier(a.examples, kind, {"s", "cs", "o"})
    # A merge pipe (or stdin) can only be consumed once. Keep its compact
    # binary representation across model evaluations and expand one batch at a time.
    with _input(source) as stream:
        if kind == "ark":
            archive = stream.read()
        elif kind == "scp":
            locations = list(_records(stream))
        else:
            p.error("expected an ark or scp chain example table")

    def batches():
        if kind == "ark":
            yield from iter_chain_batches(io.BytesIO(archive))
        else:
            yield from _scp_batches(locations)

    denominators = {}

    def objective(data):
        net = _native._FeedForwardNnet(data)
        total = weight = 0.
        seen = 0
        for batch in batches():
            seen += 1
            lang = _language(batch.key)
            node = f"output-{lang}" if batch.output_name == "output" else batch.output_name
            if lang not in denominators:
                graph = (a.denominator / f"{lang}.den.fst").read_bytes()
                denominators[lang] = load_denominator(graph, batch.num_pdfs, a.leaky_hmm_coefficient)
            mean, aux = net.train_minibatch_sgd(
                batch.features, batch.ivectors, batch.output_rows, batch.numerator,
                denominators[lang], node, [], batch.weight, a.xent_regularize,
                0., a.l2_regularize, 0., 0.)
            frames = sum(map(len, batch.output_rows))
            total += (mean + aux) * frames
            weight += batch.weight * frames * (2 if a.xent_regularize else 1)
        if not seen:
            raise ValueError("empty chain combination archive")
        if weight <= 0:
            raise ValueError("chain combination has no positive supervision weight")
        return total / weight if math.isfinite(total) else -math.inf

    best = _read(a.models[0])
    average = _native._StackedRaw(best)
    initial = best_value = objective(best)
    best_n = 1
    print(f"objective function using the last model is {initial:.6g}", file=sys.stderr)
    step = math.ceil(len(a.models) / a.max_objective_evaluations)
    for n, path in enumerate(a.models[1:], 2):
        average._scale((n - 1) / n)
        average._add_model(_native._StackedRaw(_read(path)), 1 / n)
        if (n - 1) % step == 0 or n == len(a.models):
            candidate = average.to_bytes(True)
            value = objective(candidate)
            print(f"Combining last {n} models, objective function is {value:.6g}", file=sys.stderr)
            if value > best_value:
                best, best_value, best_n = candidate, value, n
    print(f"Combining {best_n} nnets, objective function changed from {initial:.6g} to {best_value:.6g}", file=sys.stderr)
    _write(a.output, best if a.binary == "true" else _native._StackedRaw(best).to_bytes(False))
