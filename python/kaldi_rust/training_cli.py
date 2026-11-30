"""Kaldi diagonal-GMM training statistics and maximum-likelihood estimation."""
import argparse
import heapq
import math
from pathlib import Path
import sys
import tempfile

from . import _native
from .cli import _input
from .feature_cli import _objects, _output
from .phone_cli import iter_alignments


def _parser(command):
    p = argparse.ArgumentParser(prog=command, allow_abbrev=False)
    p.add_argument("--binary", choices=("true",), default="true")
    return p


def _read(name):
    with _input(name) as src:
        return src.read()


def _write(name, data):
    with _output(name) as dest:
        dest.write(data)


def gmm_acc_stats_ali():
    p = _parser("gmm-acc-stats-ali")
    p.add_argument("model")
    p.add_argument("features")
    p.add_argument("alignments")
    p.add_argument("output")
    args = p.parse_args()
    model = _native._AlignmentModel(_read(args.model), 1, 1)
    stats = _native.GmmAccumulators(model)
    alignments = dict(iter_alignments(args.alignments))
    done = 0
    for key, rows in _objects(args.features):
        ids = alignments.get(key)
        if ids is None or not stats.accumulate(model, rows, ids):
            print(f"missing or wrong-length alignment for {key}", file=sys.stderr)
            continue
        done += 1
    _write(args.output, stats.bytes())
    return 0 if done else 1


def gmm_sum_accs():
    p = _parser("gmm-sum-accs")
    p.add_argument("output")
    p.add_argument("inputs", nargs="+")
    args = p.parse_args()
    stats = _native.GmmAccumulators.read(_read(args.inputs[0]))
    for name in args.inputs[1:]:
        stats.add(_native.GmmAccumulators.read(_read(name)))
    _write(args.output, stats.bytes())


def gmm_acc_stats_twofeats():
    from .align_cli import _features
    from .posterior_cli import _posterior_lookup

    p = _parser("gmm-acc-stats-twofeats")
    p.add_argument("model")
    p.add_argument("scoring_features")
    p.add_argument("statistics_features")
    p.add_argument("posteriors")
    p.add_argument("output")
    args = p.parse_args()
    model = _native._AlignmentModel(_read(args.model), 0, 0)
    stats = None
    done = 0
    with _features(args.statistics_features) as second, _posterior_lookup(args.posteriors) as posts:
        for key, first in _objects(args.scoring_features):
            other, post = second(key), posts(key)
            if other is None or post is None:
                print(f"Missing second features or posteriors for {key}", file=sys.stderr)
                continue
            if stats is None:
                stats = _native.GmmAccumulators(model, _native._feature_shape(other)[1])
            if stats.accumulate_two_features(model, first, other, post):
                done += 1
            else:
                print(f"Skipping {key} with inconsistent frame counts", file=sys.stderr)
    if stats is not None:
        _write(args.output, stats.bytes())
    return 0 if done else 1


def _split_targets(occupancies, target, power, minimum):
    # Kaldi allocates from one component per pdf. A pdf which already exceeds
    # its allocation keeps its components when only --mix-up was requested.
    counts = [1] * len(occupancies)
    mass = [occ ** power for occ in occupancies]
    heap = [(-value, i) for i, value in enumerate(mass) if value > 0]
    heapq.heapify(heap)
    remaining = target - len(occupancies)
    while remaining > 0 and heap:
        _, i = heapq.heappop(heap)
        if (counts[i]+1) * minimum >= occupancies[i]:
            continue
        counts[i] += 1
        remaining -= 1
        heapq.heappush(heap, (-mass[i] / counts[i], i))
    return counts


def gmm_est():
    p = _parser("gmm-est")
    p.add_argument("--min-variance", type=float, default=0.001)
    p.add_argument("--min-gaussian-occupancy", type=float, default=10)
    p.add_argument("--min-gaussian-weight", type=float, default=1e-5)
    p.add_argument("--remove-low-count-gaussians", choices=("true","false"), default="true")
    p.add_argument("--transition-floor", type=float, default=0.01)
    p.add_argument("--transition-min-count", type=float, default=5)
    p.add_argument("--share-for-pdfs", choices=("false",), default="false")
    p.add_argument("--update-flags", default="mvwt")
    p.add_argument("--mix-up", type=int, default=0)
    p.add_argument("--mix-down", type=int, choices=(0,), default=0)
    p.add_argument("--power", type=float, default=0.2)
    p.add_argument("--min-count", type=float, default=20)
    p.add_argument("--perturb-factor", type=float, default=0.01)
    p.add_argument("--write-occs")
    p.add_argument("model")
    p.add_argument("statistics")
    p.add_argument("output")
    args = p.parse_args()
    flags = set(args.update_flags.replace("a","mvwt"))
    if flags not in (set("mvw"), set("mvwt")):
        p.error("currently supports joint means, variances and weights, with optional transitions")
    if args.mix_up < 0 or not all(math.isfinite(x) and x >= 0 for x in
                                  (args.power, args.min_count, args.perturb_factor)):
        p.error("invalid mixture splitting options")
    stats = _native.GmmAccumulators.read(_read(args.statistics))
    data = _read(args.model)
    if "t" in flags:
        data = _native.update_transitions(data, stats.transition_counts,
                                          args.transition_floor, args.transition_min_count)
    with tempfile.TemporaryDirectory() as folder:
        source, result = Path(folder)/"input", Path(folder)/"output"
        source.write_bytes(data)
        old = _native.read_gmm_pdfs(source)
        per_pdf = stats.pdf_stats
        if len(old) != len(per_pdf):
            p.error("model and accumulator pdf counts differ")
        models = [pdf.estimate(s, min_variance=args.min_variance,
                               min_gaussian_weight=args.min_gaussian_weight,
                               min_gaussian_occupancy=args.min_gaussian_occupancy,
                               remove_low_count_gaussians=args.remove_low_count_gaussians == "true")
                  for pdf, s in zip(old, per_pdf)]
        occs = [sum(s.occupancy) for s in per_pdf]
        if args.mix_up:
            targets = _split_targets(occs, args.mix_up, args.power, args.min_count)
            models = _native.split_gmm_pdfs(models, targets, args.perturb_factor)
        _native.write_gmm_pdfs(source, result, models)
        if args.write_occs:
            _write(args.write_occs, (" [ " + " ".join(f"{x:.8g}" for x in occs) + " ]\n").encode())
        _write(args.output, result.read_bytes())

def _posterior_stats(signed):
    from .posterior_cli import _posterior_lookup
    parser = argparse.ArgumentParser(prog="gmm-acc-stats2" if signed else "gmm-acc-stats", allow_abbrev=False)
    parser.add_argument("--binary", choices=("true", "false"), default="true")
    parser.add_argument("--update-flags", default="mvwt")
    parser.add_argument("model")
    parser.add_argument("features")
    parser.add_argument("posteriors")
    parser.add_argument("output")
    if signed:
        parser.add_argument("denominator")
    args = parser.parse_args()
    bits = {"m": 1, "v": 2, "w": 4, "t": 8, "a": 15}
    flags = 0
    for flag in args.update_flags:
        if flag not in bits:
            parser.error(f"unknown GMM update flag {flag!r}")
        flags |= bits[flag]
    model = _native._AlignmentModel(_read(args.model), 0, 0)
    stats = _native.GmmAccumulators(model)
    den = _native.GmmAccumulators(model) if signed else None
    done = 0
    with _posterior_lookup(args.posteriors) as get:
        for key, features in _objects(args.features):
            post = get(key)
            if post is None or not stats.accumulate_posterior(model, features, post, True if signed else None):
                print(f"missing or wrong-length posterior for {key}", file=sys.stderr)
                continue
            if signed:
                den.accumulate_posterior(model, features, post, False)
            done += 1
    binary = args.binary == "true"
    _write(args.output, stats.bytes(binary, flags))
    if signed:
        _write(args.denominator, den.bytes(binary, flags))
    return 0 if done else 1


def gmm_acc_stats():
    return _posterior_stats(False)


def gmm_acc_stats2():
    return _posterior_stats(True)
