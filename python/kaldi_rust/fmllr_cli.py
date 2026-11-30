"""Estimate per-speaker or per-utterance feature-space affine transforms."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager, ExitStack
import sys

from . import _native
from .align_cli import _features, _writer
from .cli import _input, _records, _specifier
from .feature_cli import _objects
from .lda_training_cli import _matrix
from .training_cli import _read


@contextmanager
def _lookup(spec, iterator, wanted):
    # Speaker groups can reorder the utterances. Keep only records that an
    # outstanding utterance still needs, releasing each after its final use.
    remaining = Counter(wanted) if wanted is not None else None
    pending = {}
    with closing(iterator(spec)) as records:
        def get(key):
            if key not in pending:
                for label, value in records:
                    if remaining is None or remaining[label]:
                        pending[label] = value
                    if label == key:
                        break
            if remaining is not None and remaining[key] > 1:
                remaining[key] -= 1
                return pending.get(key)
            if remaining is not None:
                remaining[key] = 0
            return pending.pop(key, None)
        yield get


def _estimate(argv, *, gaussian=False, iter_posts=None):
    if iter_posts is None:
        from .posterior_cli import iter_posteriors
        iter_posts = iter_posteriors
    name = "gmm-est-fmllr-gpost" if gaussian else "gmm-est-fmllr"
    parser = argparse.ArgumentParser(prog=name, allow_abbrev=False)
    parser.add_argument("--fmllr-update-type", choices=("full", "diag", "offset", "none"), default="full")
    parser.add_argument("--fmllr-min-count", type=float, default=500.)
    parser.add_argument("--fmllr-num-iters", type=int, default=40)
    parser.add_argument("--spk2utt")
    parser.add_argument("model")
    parser.add_argument("features")
    parser.add_argument("posteriors")
    parser.add_argument("transforms")
    args = parser.parse_args(argv)
    if args.fmllr_num_iters < 0:
        parser.error("negative number of fMLLR iterations")
    model = _native._AlignmentModel(_read(args.model), 0., 0.)
    dim = model.info()[4]
    groups = None
    if args.spk2utt:
        src, _ = _specifier(args.spk2utt, "ark", {"s", "cs", "t"})
        with _input(src) as stream:
            groups = [(spk, utts.split()) for spk, utts in _records(stream)]
    wanted = [k for _, keys in groups for k in keys] if groups is not None else None
    done = 0
    with ExitStack() as stack:
        get_post = stack.enter_context(_lookup(args.posteriors, iter_posts, wanted))
        write, text = stack.enter_context(_writer(args.transforms))
        def update(acc, key, feats):
            post = get_post(key)
            if feats is None or post is None:
                return False
            if gaussian:
                return acc.accumulate_gpost(model, feats, post)
            return acc.accumulate(model, feats, post)
        def emit(key, acc):
            rows, _, _ = acc.estimate(args.fmllr_min_count, args.fmllr_num_iters)
            write(key, _matrix(rows, not text))
        if groups is None:
            for key, feats in _objects(args.features):
                acc = _native._FmllrStats(dim, args.fmllr_update_type)
                if update(acc, key, feats):
                    emit(key, acc)
                    done += 1
        else:
            if args.features.partition(":")[0].split(",")[0] == "scp":
                get_feat = stack.enter_context(_features(args.features))
            else:
                get_feat = stack.enter_context(_lookup(args.features, _objects, wanted))
            for spk, keys in groups:
                acc = _native._FmllrStats(dim, args.fmllr_update_type)
                for key in keys:
                    if update(acc, key, get_feat(key)):
                        done += 1
                    else:
                        print(f"Skipping missing or mismatched utterance {key}", file=sys.stderr)
                emit(spk, acc)
    return 0 if done else 1


def gmm_est_fmllr():
    return _estimate(sys.argv[1:])
