"""Acoustic and speaker inputs for Kaldi feed-forward decoding and scoring."""
from . import ChainTdnn, _native
from .align_cli import _features, _lookup_table
from .cli import _transcripts
from .feature_cli import _objects
from .vector_tools_cli import _float_vector


def score_options(p):
    p.add_argument("--frames-per-chunk", type=int, default=50)
    p.add_argument("--frame-subsampling-factor", type=int, default=1)
    p.add_argument("--online-ivectors")
    p.add_argument("--online-ivector-period", type=int, default=0)
    p.add_argument("--ivectors")
    p.add_argument("--utt2spk")
    # All supported networks are feed-forward. Additional input context requested
    # by Kaldi's chunk compiler leaves their output and online i-vector time unchanged.
    for option, default in (("extra-left-context", 0), ("extra-right-context", 0),
                            ("extra-left-context-initial", -1), ("extra-right-context-final", -1)):
        p.add_argument("--" + option, type=int, default=default)


def validate_inputs(args, p, ivector_dim):
    if args.frame_subsampling_factor < 1 or args.frames_per_chunk < 1:
        p.error("frame-subsampling-factor and frames-per-chunk must be positive")
    if args.extra_left_context < 0 or args.extra_right_context < 0:
        p.error("extra input context must be nonnegative")
    if args.ivectors and args.online_ivectors:
        p.error("specify only one i-vector source")
    if args.online_ivectors and args.online_ivector_period < 1:
        p.error("online i-vectors require a positive --online-ivector-period")
    if args.utt2spk and not args.ivectors:
        p.error("--utt2spk requires --ivectors")
    if bool(args.ivectors or args.online_ivectors) != bool(ivector_dim):
        p.error(f"the network expects an i-vector dimension of {ivector_dim}")


def with_ivectors(stack, args, jobs):
    online_lookup = stack.enter_context(_features(args.online_ivectors)) if args.online_ivectors else None
    vector_lookup = (stack.enter_context(_lookup_table(
        args.ivectors, lambda spec: _objects(spec, _float_vector), _float_vector))
        if args.ivectors else None)
    speakers = {}
    if args.utt2spk:
        for utt, values in _transcripts(args.utt2spk):
            if len(values) != 1:
                raise ValueError(f"invalid speaker for {utt}")
            speakers[utt] = values[0]

    for key, graph, features in jobs:
        ivector = online = None
        if online_lookup is not None:
            online = online_lookup(key)
            if online is None:
                features = None
        if vector_lookup is not None:
            speaker = speakers.get(key) if args.utt2spk else key
            vector = vector_lookup(speaker) if speaker is not None else None
            if vector is None:
                features = None
            else:
                ivector = vector.values()
        yield key, graph, features, ivector, online


def scorer(body, acoustic_model):
    if body.startswith(b"\0B"):
        model = _native._FeedForwardNnet(body)
        return model, model.ivector_dim, model.scores
    if acoustic_model:
        model, priors = _native._tdnn_read_am(body)
    else:
        model, priors = ChainTdnn.from_bytes(body), []
    def score(features, factor, chunk, ivector, online, period, acoustic_scale=1., apply_exp=False):
        return model._decode_scores(features, factor, chunk, priors, acoustic_scale, apply_exp)
    return model, 0, score
