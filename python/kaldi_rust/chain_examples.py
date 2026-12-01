"""Read binary Kaldi NnetChainExamples and their merged training minibatches."""
from dataclasses import dataclass, field
import math
import struct

from . import _native
from .feature_cli import _read_exact


@dataclass
class ChainExample:
    key: str
    features: list
    output_rows: list
    numerator: _native.ChainGraph
    num_pdfs: int
    weight: float
    deriv_weights: list
    num_arcs: int


@dataclass
class ChainBatch:
    key: str
    output_name: str
    features: list
    output_rows: list
    numerator: _native.ChainGraph
    num_pdfs: int
    weight: float
    deriv_weights: list
    num_arcs: int
    ivectors: list = field(default_factory=list)


def _token(stream, *, end_ok=False):
    char = stream.read(1)
    while char and char.isspace():
        char = stream.read(1)
    if not char and end_ok:
        return None
    token = bytearray()
    while char and not char.isspace():
        token.extend(char)
        char = stream.read(1)
    if not char:
        raise ValueError("truncated chain example token")
    return bytes(token)


def _expect(stream, name):
    token = _token(stream)
    if token != name:
        raise ValueError(f"expected {name!r} in chain example, got {token!r}")


def _basic(stream, fmt="i"):
    if _read_exact(stream, 1) != b"\x04":
        raise ValueError("invalid Kaldi basic type size")
    return struct.unpack("<" + fmt, _read_exact(stream, 4))[0]


def _count(stream):
    n = _basic(stream)
    if n < 0:
        raise ValueError("negative chain example element count")
    return n


def _indexes(stream):
    _expect(stream, b"<I1V>")
    result = []
    n = t = 0
    for _ in range(_count(stream)):
        delta, = struct.unpack("b", _read_exact(stream, 1))
        if -125 < delta < 125:
            t += delta
        elif delta == 127:
            n, t, x = (_basic(stream) for _ in range(3))
            if n < 0 or x != 0:
                raise ValueError("expected valid sequence indexes and x=0 in chain example")
        else:
            raise ValueError("invalid compressed chain example index")
        result.append((n, t))
    return result


def _matrix(stream):
    # NnetIo embeds the ordinary GeneralMatrix body without an archive marker.
    token = _token(stream)
    if token in (b"FM", b"DM"):
        size = 10
    elif token in (b"CM", b"CM2", b"CM3"):
        size = 16
    else:
        raise ValueError(f"unsupported chain feature matrix type {token!r}")
    header = b"\0B" + token + b" " + _read_exact(stream, size)
    return _native._decode_feature_matrix(header + _read_exact(stream, _native._feature_payload_size(header)))


def _compact_acceptor(stream, pdfs, frames):
    # OpenFst compact_acceptor v2 stores state offsets followed by packed
    # (label, tropical cost, destination) triples, including final markers.
    if _read_exact(stream, 4) != struct.pack("<i", 2125659606):
        raise ValueError("invalid compact FST magic in chain supervision")
    for expected in (b"compact_acceptor", b"standard"):
        n, = struct.unpack("<i", _read_exact(stream, 4))
        if n != len(expected) or _read_exact(stream, n) != expected:
            raise ValueError("expected a standard compact_acceptor FST")
    version, flags, _, start, states, narcs = struct.unpack("<iiQqqq", _read_exact(stream, 40))
    if version != 2 or flags != 0:
        raise ValueError("expected unaligned compact_acceptor v2 without symbol tables")
    if not 0 <= start < states or narcs < 0:
        raise ValueError("invalid compact FST dimensions")
    offsets = [n for n, in struct.iter_unpack("<I", _read_exact(stream, 4 * (states + 1)))]
    if offsets[0] or not narcs <= offsets[-1] <= narcs + states:
        raise ValueError("invalid compact FST offsets or arc count")
    data = _read_exact(stream, 12 * offsets[-1])
    arcs = []
    has_epsilons = False
    finals = [-math.inf] * states
    times = [-1] * states
    times[start] = 0
    for s, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        if not begin <= end <= offsets[-1] or times[s] < 0:
            raise ValueError("expected a connected, time-ordered chain supervision FST")
        for i in range(begin, end):
            label, cost, dst = struct.unpack_from("<ifi", data, 12 * i)
            if label == -1 and dst == -1:
                if i != begin or times[s] != frames or not math.isfinite(cost):
                    raise ValueError("invalid compact FST final state")
                finals[s] = -cost
            else:
                next_time = times[s] + (label != 0)
                if not (0 <= label <= pdfs and s < dst < states and times[dst] in (-1, next_time)):
                    raise ValueError("invalid time, pdf+1 label or destination in chain supervision")
                times[dst] = next_time
                has_epsilons |= label == 0
                arcs.append((s, dst, label - 1, -cost))
    if len(arcs) != narcs:
        raise ValueError("compact supervision FST arc count mismatch")
    if has_epsilons:
        # Kaldi's chunk splitter can leave a pre-start epsilon fan-out in
        # unmerged examples. Match MergeSupervision's tropical RmEpsilon,
        # including the merge of arcs with identical labels and destinations.
        lines = [f"{s} {d} {pdf + 1} {-log_w}" for s, d, pdf, log_w in arcs]
        lines.extend(f"{s} {-log_w}" for s, log_w in enumerate(finals) if math.isfinite(log_w))
        fst = _native.fst_compile("\n".join(lines), "", "", "", True, True, False, False)
        fst = _native.fst_top_sort(_native.fst_rm_epsilon(fst))
        states, start, arcs, finals = _native.chain_denominator_parts(fst, pdfs)
        times = [-1] * states
        times[start] = 0
        for s, dst, _, _ in arcs:
            if times[s] < 0 or times[dst] not in (-1, times[s] + 1):
                raise ValueError("inconsistent state times after epsilon removal")
            times[dst] = times[s] + 1
    initial = [-math.inf] * states
    initial[start] = 0.0
    return _native.ChainGraph.time_synchronous(states, pdfs, arcs, initial, finals, times), narcs


def _deriv_weights(stream, frames):
    token = _token(stream)
    if token == b"</NnetChainSup>":
        return []
    if token == b"<DW2>":
        fmt = {b"FV": "<f", b"DV": "<d"}.get(_token(stream))
        if fmt is None:
            raise ValueError("invalid chain derivative weight vector")
        count = _count(stream)
        if count not in (0, frames):
            raise ValueError("chain derivative weight count differs from output frames")
        data = _read_exact(stream, count * struct.calcsize(fmt))
        weights = [v for v, in struct.iter_unpack(fmt, data)]
    elif token == b"<DW>":
        if _read_exact(stream, 1) != b"\x01":
            raise ValueError("invalid byte-weight vector in chain example")
        count, = struct.unpack("<i", _read_exact(stream, 4))
        if count not in (0, frames):
            raise ValueError("chain derivative weight count differs from output frames")
        weights = [v / 255.0 for v in _read_exact(stream, count)]
    else:
        raise ValueError(f"unexpected derivative weight token {token!r}")
    if any(w < 0 or not math.isfinite(w) for w in weights):
        raise ValueError("invalid chain frame derivative weight")
    _expect(stream, b"</NnetChainSup>")
    return weights


def read_chain_batch(stream, key):
    if _read_exact(stream, 2) != b"\0B":
        raise ValueError("expected binary Kaldi NnetChainExample")
    _expect(stream, b"<Nnet3ChainEg>")
    _expect(stream, b"<NumInputs>")
    count = _count(stream)
    if count not in (1, 2):
        raise ValueError("expected an acoustic input and optional i-vector input")
    inputs = {}
    for _ in range(count):
        _expect(stream, b"<NnetIo>")
        name = _token(stream)
        if name not in (b"input", b"ivector") or name in inputs:
            raise ValueError(f"unknown or duplicate chain input {name!r}")
        indexes = _indexes(stream)
        values = _matrix(stream)
        if len(values) != len(indexes) or not values:
            raise ValueError("chain feature count differs from input indexes")
        inputs[name] = indexes, values
        _expect(stream, b"</NnetIo>")
    if b"input" not in inputs:
        raise ValueError("missing acoustic features in chain example")
    input_indexes, input_features = inputs[b"input"]
    _expect(stream, b"<NumOutputs>")
    if _count(stream) != 1:
        raise ValueError("expected one supervision output per chain example")
    _expect(stream, b"<NnetChainSup>")
    output_name = _token(stream)
    if output_name not in (b"output", b"output-default"):
        raise ValueError(f"unexpected chain supervision output name {output_name!r}")
    output_indexes = _indexes(stream)
    _expect(stream, b"<Supervision>")
    _expect(stream, b"<Weight>")
    weight = _basic(stream, "f")
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("invalid chain supervision weight")
    _expect(stream, b"<NumSequences>")
    sequences = _count(stream)
    _expect(stream, b"<FramesPerSeq>")
    frames = _count(stream)
    if not sequences or not frames or len(output_indexes) != sequences * frames:
        raise ValueError("output indexes do not match chain supervision dimensions")
    features = [[] for _ in range(sequences)]
    input_times = [[] for _ in range(sequences)]
    for (n, t), row in zip(input_indexes, input_features):
        if n >= sequences:
            raise ValueError("feature sequence index outside minibatch")
        features[n].append(row)
        input_times[n].append(t)
    for times in input_times:
        if not times or any(b != a + 1 for a, b in zip(times, times[1:])):
            raise ValueError("expected contiguous input feature frames per sequence")
    output_rows = [[] for _ in range(sequences)]
    for i, (n, t) in enumerate(output_indexes):
        if n != i % sequences:
            raise ValueError("expected frame-major output indexes in chain minibatch")
        row = t - input_times[n][0]
        if not 0 <= row < len(features[n]):
            raise ValueError("chain supervision time is outside the input features")
        output_rows[n].append(row)
    for rows in output_rows:
        if len(rows) > 1:
            stride = rows[1] - rows[0]
            if stride <= 0 or any(b - a != stride for a, b in zip(rows, rows[1:])):
                raise ValueError("expected uniformly spaced chain output indexes")
    _expect(stream, b"<LabelDim>")
    pdfs = _count(stream)
    _expect(stream, b"<End2End>")
    if _read_exact(stream, 1) != b"F":
        raise ValueError("expected alignment-based chain supervision")
    graph, narcs = _compact_acceptor(stream, pdfs, sequences * frames)
    token = _token(stream)
    if token == b"<AlignmentPdfs>":
        # This optional auxiliary alignment does not contribute to LF-MMI.
        count = _count(stream)
        if count != sequences * frames:
            raise ValueError("auxiliary alignment length differs from chain supervision")
        _read_exact(stream, 4 * count)
        token = _token(stream)
    if token != b"</Supervision>":
        raise ValueError(f"unexpected chain supervision token {token!r}")
    raw_weights = _deriv_weights(stream, sequences * frames)
    deriv_weights = [raw_weights[n::sequences] for n in range(sequences)]
    _expect(stream, b"</Nnet3ChainEg>")
    ivectors = []
    if b"ivector" in inputs:
        indexes, vectors = inputs[b"ivector"]
        ivectors = [None] * sequences
        for (n, t), vector in zip(indexes, vectors):
            if n >= sequences or t != 0 or ivectors[n] is not None:
                raise ValueError("expected one i-vector at time zero per example sequence")
            ivectors[n] = vector
        if any(v is None for v in ivectors):
            raise ValueError("missing sequence i-vector in chain example")
    return ChainBatch(key, output_name.decode(), features, output_rows, graph, pdfs, weight,
                      deriv_weights, narcs, ivectors)


def iter_chain_batches(stream):
    """Yield minibatches, preserving each concatenated numerator graph."""
    while (key := _token(stream, end_ok=True)) is not None:
        key = key.decode("utf-8")
        try:
            yield read_chain_batch(stream, key)
        except ValueError as exc:
            raise ValueError(f"invalid chain example {key}: {exc}") from exc


def iter_chain_examples(path):
    """Yield indexed features, numerator graphs and weights from an unmerged ark."""
    with open(path, "rb") as stream:
        for batch in iter_chain_batches(stream):
            if batch.ivectors:
                raise ValueError("the single-input trainer cannot use chain i-vectors")
            if len(batch.features) != 1:
                raise ValueError("expected an unmerged single-sequence chain example")
            yield ChainExample(batch.key, batch.features[0], batch.output_rows[0], batch.numerator,
                               batch.num_pdfs, batch.weight, batch.deriv_weights[0], batch.num_arcs)
