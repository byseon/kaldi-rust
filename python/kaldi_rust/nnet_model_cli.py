"""Kaldi raw model commands for the CPU spliced affine/ReLU/affine network."""
import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import math
import sys

from . import ChainTdnn, _native
from .feature_cli import _matrix_archive_writer, _objects
from .nnet_stacked_tools import raw_model
from .nnet_forward import score_options, scorer, validate_inputs, with_ivectors
from .phone_cli import _float32
from .training_cli import _read, _write


def compute_main(argv=None):
    p = argparse.ArgumentParser(prog="nnet3-compute", description=__doc__, allow_abbrev=False)
    p.add_argument("--apply-exp", choices=("true", "false"), default="false")
    p.add_argument("--use-gpu", choices=("no", "optional"), default="no")
    p.add_argument("--use-priors", choices=("true", "false"), default="false")
    score_options(p)
    p.add_argument("--acoustic-scale", type=float, default=1.)
    p.add_argument("raw_nnet")
    p.add_argument("features")
    p.add_argument("output")
    a = p.parse_args(argv)
    if min(a.frame_subsampling_factor, a.frames_per_chunk) < 1 or not math.isfinite(a.acoustic_scale):
        p.error("frame counts must be positive and the acoustic scale must be finite")
    body = _read(a.raw_nnet)
    use_priors = a.use_priors == "true"
    if use_priors:
        _, body = _split_am(body)
    _, ivector_dim, score = scorer(body, use_priors)
    validate_inputs(a, p, ivector_dim)
    done = failed = 0
    with ExitStack() as stack:
        write = stack.enter_context(_matrix_archive_writer(a.output))
        jobs = ((key, None, obj) for key, obj in _objects(a.features))
        for key, _, features, ivector, online in with_ivectors(stack, a, jobs):
            if features is None or _native._feature_shape(features)[0] == 0:
                print(f"Empty feature sequence or missing i-vector for {key}", file=sys.stderr)
                failed += 1
                continue
            write(key, score(features, a.frame_subsampling_factor, a.frames_per_chunk,
                             ivector, online, a.online_ivector_period, a.acoustic_scale,
                             a.apply_exp == "true"))
            done += 1
    print(f"Done {done} utterances, failed for {failed}", file=sys.stderr)
    return 0 if done else 1


def _edits(model, config):
    for line in config.splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if fields[0] != "rename-node" or len(fields) != 3:
            raise ValueError(f"expected rename-node old-name=... new-name=..., got {line!r}")
        names = dict(field.split("=", 1) for field in fields[1:])
        if names.keys() != {"old-name", "new-name"}:
            raise ValueError(f"invalid rename-node directive: {line!r}")
        model._rename_node(names["old-name"], names["new-name"])


def _copy_options(p):
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("--learning-rate", type=float, default=-1.)
    p.add_argument("--scale", type=float, default=1.)
    p.add_argument("--edits", default="", help="semicolon-separated rename-node directives")
    p.add_argument("--edits-config", help="file of rename-node directives")
    p.add_argument("input")
    p.add_argument("output")


def _modify(a, p, model):
    if not all(map(math.isfinite, (a.scale, a.learning_rate))):
        p.error("scale and learning rate must be finite")
    if a.learning_rate >= 0:
        model._set_learning_rate(a.learning_rate)
    if a.scale != 1.:
        model._scale(a.scale)
    if a.edits_config:
        _edits(model, _read(a.edits_config).decode())
    _edits(model, a.edits.replace(";", "\n"))


def copy_main(argv=None):
    p = argparse.ArgumentParser(prog="nnet3-copy", description=__doc__, allow_abbrev=False)
    _copy_options(p)
    a = p.parse_args(argv)
    model = raw_model(_read(a.input))
    _modify(a, p, model)
    _write(a.output, model.to_bytes(a.binary == "true"))


def _split_am(data):
    trans = _native.copy_transition_model(data, True)
    if data.startswith(b"\0B"):
        # Binary transition lengths are determined by parsing their encoded fields.
        body = b"\0B" + data[len(trans):]
    else:
        body = data.split(b"</TransitionModel>", 1)[1].lstrip()
    return trans, body


def _load_am(name):
    trans, body = _split_am(_read(name))
    model, priors = _native._tdnn_read_am(body)
    return trans, model, priors


def _write_am(name, trans, model, priors, binary):
    prefix = trans if binary else _native.copy_transition_model(trans, False)
    _write(name, prefix + _native._tdnn_write_am(model, priors, binary))


def am_init_main(argv=None):
    p = argparse.ArgumentParser(prog="nnet3-am-init", description=__doc__, allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("transition_inputs", nargs="+", help="transition model, or tree and topology")
    p.add_argument("raw_nnet")
    p.add_argument("output")
    a = p.parse_args(argv)
    if len(a.transition_inputs) == 1:
        trans = _native.copy_transition_model(_read(a.transition_inputs[0]), True)
    elif len(a.transition_inputs) == 2:
        tree, topo = a.transition_inputs
        trans = _native._tdnn_tree_transitions(_read(tree), _read(topo).decode(), True)
    else:
        p.error("expected a transition model, or a binary tree and text topology")
    raw = _read(a.raw_nnet)
    if a.binary == "true" and raw.startswith(b"\0B"):
        import struct
        model = _native._FeedForwardNnet(raw)
        contexts = (b"<LeftContext> " + struct.pack("<Bi", 4, model.left_context) +
                    b"<RightContext> " + struct.pack("<Bi", 4, model.right_context))
        _write(a.output, trans + raw[2:] + contexts + b"<Priors> FV " + struct.pack("<Bi", 4, 0))
    else:
        model = ChainTdnn.from_bytes(raw)
        _write_am(a.output, trans, model, [], a.binary == "true")


def am_copy_main(argv=None):
    p = argparse.ArgumentParser(prog="nnet3-am-copy", description=__doc__, allow_abbrev=False)
    _copy_options(p)
    p.add_argument("--raw", choices=("true", "false"), default="false")
    p.add_argument("--set-raw-nnet", help="raw neural network replacing the existing network")
    a = p.parse_args(argv)
    trans, model, priors = _load_am(a.input)
    if a.set_raw_nnet:
        model = ChainTdnn.from_bytes(_read(a.set_raw_nnet))
        if model.output_name != "output":
            p.error("the replacement acoustic model requires a node named output")
        if len(priors) != model.num_pdfs:
            priors = []
    _modify(a, p, model)
    if model.output_name != "output":
        p.error("an acoustic model requires a node named output")
    binary = a.binary == "true"
    if a.raw == "true":
        _write(a.output, model.to_bytes(binary))
    else:
        _write_am(a.output, trans, model, priors, binary)


def am_adjust_priors_main(argv=None):
    p = argparse.ArgumentParser(prog="nnet3-am-adjust-priors", description=__doc__, allow_abbrev=False)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("--prior-floor", type=float, default=1e-15,
                   help="accepted by the pinned Kaldi command, which leaves zero priors at zero")
    p.add_argument("input")
    p.add_argument("posterior_counts")
    p.add_argument("output")
    a = p.parse_args(argv)
    trans, model, _ = _load_am(a.input)
    priors = _native._tdnn_adjust_priors(_read(a.posterior_counts), model.num_pdfs)
    _write_am(a.output, trans, model, priors, a.binary == "true")


def info_main(argv=None):
    p = argparse.ArgumentParser(prog="nnet3-info", description=__doc__, allow_abbrev=False)
    p.add_argument("raw_nnet")
    a = p.parse_args(argv)
    sys.stdout.write(raw_model(_read(a.raw_nnet))._info())


def am_info_main(argv=None):
    p = argparse.ArgumentParser(prog="nnet3-am-info", description=__doc__, allow_abbrev=False)
    p.add_argument("model")
    a = p.parse_args(argv)
    _, model, priors = _load_am(a.model)
    sys.stdout.write(model._info(priors))


def average_main(argv=None):
    p = argparse.ArgumentParser(prog="nnet3-average", description=__doc__, allow_abbrev=False)
    p.add_argument("--weights", default="", help="colon-separated input model weights")
    p.add_argument("--num-threads", type=int, default=-1)
    p.add_argument("--binary", choices=("true", "false"), default="true")
    p.add_argument("models", nargs="+")
    p.add_argument("output")
    a = p.parse_args(argv)
    n = len(a.models)
    weights = ([_float32(float(x)) for x in a.weights.split(":") if x]
               if a.weights else [_float32(1 / n)] * n)
    if len(weights) != n:
        p.error(f"expected {n} model weights")
    total = 0.
    for weight in weights:
        total = _float32(total + weight)
    if not math.isfinite(total) or total == 0.:
        p.error("model weights must have a finite, nonzero sum")
    weighted = [(path, _float32(weight / total)) for path, weight in zip(a.models, weights)]
    threads = a.num_threads if a.num_threads > 0 else (3 if n > 10 else 2 if n > 5 else 1)
    threads = max(1, min(threads, n // 2))

    def read_group(group):
        # Native Kaldi sums one strided subset per reader, then sums the groups.
        path, weight = group[0]
        result = raw_model(_read(path))
        result._scale(weight)
        for path, weight in group[1:]:
            result._add_model(raw_model(_read(path)), weight)
        return result

    if threads == 1:
        result = read_group(weighted)
    else:
        with ThreadPoolExecutor(max_workers=threads) as readers:
            groups = readers.map(read_group, [weighted[i::threads] for i in range(threads)])
            result = next(groups)
            for partial in groups:
                result._add_model(partial, 1.)
    _write(a.output, result.to_bytes(a.binary == "true"))
