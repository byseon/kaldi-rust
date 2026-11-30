"""Compare reachable transitions and path costs of two deterministic standard vector FSTs.

State IDs can differ, and equivalent suffixes can be merged in one graph. A
paired-state traversal checks every reachable input arc, output and final state.
Accumulated cost differences along the first path to each pair are potentials.
Subsequent paths to the pair must imply the same potential within delta.
"""
import argparse
from array import array
import json
import math
import mmap
from pathlib import Path
import struct


HEADER = bytes.fromhex("d6fdb27e06000000") + b"vector\x08\0\0\0standard"
STATE = struct.Struct("<fq")
ARC = struct.Struct("<iifi")


class Graph:
    def __init__(self, path):
        with path.open("rb") as stream:
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        if self.data[:len(HEADER)] != HEADER:
            raise ValueError(f"expected a standard vector FST at {path}")
        version, flags, _, self.start, states, _ = struct.unpack_from("<iiQqqq", self.data, len(HEADER))
        if version != 2 or flags != 0:
            raise ValueError("expected a v2 vector FST without embedded symbols or alignment")
        offset = len(HEADER) + 40
        self.offsets = array("Q")
        for _ in range(states):
            self.offsets.append(offset)
            _, count = STATE.unpack_from(self.data, offset)
            offset += STATE.size + ARC.size * count
        if offset != len(self.data):
            raise ValueError(f"incorrect vector FST size at {path}")

    def state(self, state):
        offset = self.offsets[state]
        final, count = STATE.unpack_from(self.data, offset)
        offset += STATE.size
        arcs = {}
        for _ in range(count):
            label, output, weight, dest = ARC.unpack_from(self.data, offset)
            if not math.isfinite(weight) or not 0 <= dest < len(self.offsets):
                raise ValueError(f"invalid arc at state {state}")
            if label in arcs:
                raise ValueError("input graph must be deterministic")
            arcs[label] = output, weight, dest
            offset += ARC.size
        return final, arcs


def compare(left, right, delta):
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and nonnegative")
    if left.start < 0 or right.start < 0:
        raise ValueError("expected nonempty graphs")
    start = (left.start << 32) | right.start
    queue = array("Q", [start])
    potentials = {start: 0.0}
    revisits = finals = transitions = 0
    final_errors = revisit_errors = 0
    max_final = max_revisit = max_arc = 0.0
    for pair in queue:
        lstate, rstate = pair >> 32, pair & 0xffffffff
        cost = potentials[pair]
        lf, la = left.state(lstate)
        rf, ra = right.state(rstate)
        if la.keys() != ra.keys() or (lf == math.inf) != (rf == math.inf):
            raise ValueError(f"reachable labels or final status differ at state pair {(lstate, rstate)}")
        if math.isnan(lf) or math.isnan(rf) or lf == -math.inf or rf == -math.inf:
            raise ValueError("invalid final weight")
        if math.isfinite(lf):
            finals += 1
            difference = abs(cost + lf - rf)
            max_final = max(max_final, difference)
            final_errors += difference > delta
        for label, (lo, lw, ld) in la.items():
            ro, rw, rd = ra[label]
            if lo != ro:
                raise ValueError(f"output differs on label {label} at state pair {(lstate, rstate)}")
            transitions += 1
            max_arc = max(max_arc, abs(lw-rw))
            dest = (ld << 32) | rd
            potential = cost + lw - rw
            if dest in potentials:
                revisits += 1
                difference = abs(potentials[dest] - potential)
                max_revisit = max(max_revisit, difference)
                revisit_errors += difference > delta
            else:
                potentials[dest] = potential
                queue.append(dest)
    return dict(reachable_pairs=len(queue), transitions=transitions, final_pairs=finals,
                revisit_arcs=revisits, revisit_arcs_above_delta=revisit_errors, finals_above_delta=final_errors,
                max_single_arc_difference=max_arc,
                max_final_path_difference=max_final, max_revisit_path_difference=max_revisit,
                delta=delta, passed=max(max_final,max_revisit) <= delta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--delta", type=float, default=1/1024)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    result = compare(Graph(args.left), Graph(args.right), args.delta)
    result.update(left=str(args.left.resolve()), right=str(args.right.resolve()))
    text = json.dumps(result, indent=2)
    if args.report:
        args.report.write_text(text + "\n")
    print(text)
    raise SystemExit(0 if result["passed"] else 1)
