"""Train an LF-MMI TDNN on aligned Kaldi feature archives."""
import argparse
from contextlib import closing
import gzip
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import random
import tempfile

from . import _native
from .cli import _records
from .feature_cli import _Locations
from .phone_cli import _archive_vectors
from .training_device import add_device_arguments, configure_device, device_request


def _table(path, root, *, locations=False, limit=None):
    records = {}
    with path.open("rb") as stream:
        for key, value in islice(_records(stream), limit):
            if key in records or not value:
                raise ValueError(f"invalid or duplicate entry {key} in {path}")
            if locations:
                if value.endswith("|"):
                    raise ValueError(f"expected a matrix archive path for {key} in {path}")
                value = str(root / value)
            records[key] = value
    return records


def _supervision(directory, keys, model):
    labels, phones = {}, []
    shards = sorted(directory.glob("ali.*.gz"))
    if not shards:
        raise ValueError(f"no ali.*.gz alignment shards in {directory}")
    for shard in shards:
        with gzip.open(shard, "rb") as stream:
            for key, tids in _archive_vectors(stream):
                if key not in keys:
                    continue
                if key in labels or not tids:
                    raise ValueError(f"duplicate or empty alignment for {key}")
                labels[key] = model.pdf_ids(tids)
                phones.append([phone for phone, _ in model.phone_lengths(tids)])
    missing = keys - labels.keys()
    if missing:
        raise ValueError(f"missing alignment for {len(missing)} utterances including {min(missing)}")
    return labels, phones


def load_denominator(binary, num_pdfs, leak=0.0):
    size, start, arcs, finals = _native.chain_denominator_parts(binary, num_pdfs)
    return _native.ChainGraph.kaldi_denominator(size, num_pdfs, arcs, start, finals, leak)


def train(args, work):
    root = args.recipe_dir.resolve()
    data = root / args.data_dir
    alignment = root / args.alignment_dir
    feats = _table(data / "feats.scp", root, locations=True, limit=args.limit)
    if not feats:
        raise ValueError("empty feature set")
    spk = _table(data / "utt2spk", root)
    cmvn_files = _table(data / "cmvn.scp", root, locations=True)
    model = (alignment / "final.mdl").read_bytes()
    tree = (alignment / "tree").read_bytes()
    tm = _native.TransitionModel(model)
    num_pdfs = tm.info()[1]
    labels, phones = _supervision(alignment, feats.keys(), tm)
    phone_lm = _native.chain_phone_lm(phones, 2, 2, 0)
    (work / "phone_lm.fst").write_bytes(phone_lm)
    den_bytes = _native.build_chain_den_fst(phone_lm, tree, model)
    (work / "den.fst").write_bytes(den_bytes)
    (work / "normalization.fst").write_bytes(_native.chain_normalization_fst(den_bytes, num_pdfs))
    den = load_denominator(den_bytes, num_pdfs, args.leaky_hmm_coefficient)
    # The numerator is a single forced path, weighted by its probability in
    # the non-leaky normalization graph. This constant has zero derivative.
    path_mass = {key: den.alignment_log_mass(ids) for key, ids in labels.items()}
    keys = list(feats)
    frames = sum(map(len, labels.values()))

    with closing(_Locations()) as archives:
        cmvn = {s: _native._decode_feature_matrix(archives.get(cmvn_files[s]))
                for s in sorted({spk[key] for key in keys})}

        def features(key):
            raw = _native._decode_feature_matrix(archives.get(feats[key]))
            if not raw or len(raw) != len(labels[key]):
                raise ValueError(f"feature and alignment frame counts disagree for {key}")
            return _native.apply_cmvn(raw, cmvn[spk[key]], norm_vars=True)

        net = _native.ChainTdnn(len(features(keys[0])[0]), args.hidden_dim,
                                num_pdfs, [-1, 0, 1], args.seed)
        device = configure_device(net, getattr(args, "device_request", None))
        net.save(work / "initial.raw")

        def objective(network):
            total = 0.0
            for key in keys:
                mean = network.objective_aligned(features(key), labels[key], den)
                total += mean * len(labels[key]) + path_mass[key]
            return total / frames

        initial = objective(net)
        history = []
        rng = random.Random(args.seed)
        for epoch in range(1, args.epochs + 1):
            order = keys.copy()
            rng.shuffle(order)
            total = 0.
            for key in order:
                mean = net.train_aligned(features(key), labels[key], den, args.learning_rate)
                total += mean * len(labels[key]) + path_mass[key]
            history.append(total / frames)
            print(f"Epoch {epoch}  {frames} frames  online LF-MMI/frame {history[-1]:.7f}", flush=True)
        net.save(work / "final.raw")
        restored = _native.ChainTdnn.load(work / "final.raw")
        final = objective(restored)
    if not all(math.isfinite(v) for v in [initial, *history, final]):
        raise ValueError("training produced a nonfinite objective")
    def digest(name):
        return hashlib.sha256((work / name).read_bytes()).hexdigest()

    report = {
        **device, "utterances": len(keys), "frames_per_epoch": frames,
        "epochs": args.epochs, "processed_training_frames": frames * args.epochs,
        "features": "speaker mean and variance normalized MFCCs",
        "input_dim": net.input_dim, "hidden_dim": net.hidden_dim, "num_pdfs": num_pdfs,
        "offsets": list(net.offsets), "seed": args.seed, "learning_rate": args.learning_rate,
        "leaky_hmm_coefficient": args.leaky_hmm_coefficient, "frame_subsampling_factor": 1,
        "numerator": "forced pdf sequence with denominator normalization",
        "denominator": "phone bigram and transition-model HMM",
        "initial_lf_mmi_per_frame": initial, "epoch_online_lf_mmi_per_frame": history,
        "reloaded_final_lf_mmi_per_frame": final,
        "sha256": {name: digest(name) for name in ("initial.raw", "final.raw", "den.fst", "normalization.fst", "phone_lm.fst")},
    }
    (work / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def publish(args, trainer):
    out = args.output.absolute()
    if out.exists():
        raise FileExistsError(f"output directory already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".chain-") as temporary:
        work = Path(temporary) / "model"
        work.mkdir()
        result = trainer(args, work)
        work.rename(out)
    print(json.dumps(result, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_device_arguments(p)
    p.add_argument("recipe_dir", type=Path, help="prepared Kaldi s5 directory")
    p.add_argument("output", type=Path, help="new experiment directory")
    p.add_argument("--data-dir", type=Path, default=Path("data/train_500short"))
    p.add_argument("--alignment-dir", type=Path, default=Path("exp/mono"))
    p.add_argument("--limit", type=int, help="use the first N entries of feats.scp")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=0.05,
                   help="SGD step size for the mean utterance objective")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--leaky-hmm-coefficient", type=float, default=0.0)
    args = p.parse_args(argv)
    args.device_request = device_request(p, args)
    if args.epochs <= 0 or args.hidden_dim <= 0 or (args.limit is not None and args.limit <= 0):
        p.error("epochs, hidden dimension and limit must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or args.seed < 0:
        p.error("expected a positive finite learning rate and a nonnegative seed")
    if not 0 <= args.leaky_hmm_coefficient < 1:
        p.error("leaky HMM coefficient must be in [0, 1)")
    publish(args, train)


if __name__ == "__main__":
    main()
