"""Feature and CMVN matrix tables for Kaldi recipe pipelines."""
import argparse
from contextlib import contextmanager, ExitStack
import subprocess
import sys

from . import _native
from .cli import _input, _records, _specifier


def _read_exact(stream, size):
    # A corrupted dimension must not request a huge allocation before the
    # underlying file is known to contain the corresponding payload.
    chunks = []
    while size:
        chunk = stream.read(min(size, 1024 * 1024))
        if not chunk:
            raise ValueError("truncated Kaldi matrix")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def _bracket_content(stream):
    # A closing bracket ends the object even if another key follows on
    # the same line. Leave the next key (or binary object) untouched.
    content = bytearray()
    while True:
        if hasattr(stream, "peek"):
            block = stream.peek(8192)
            end = block.find(b"]")
            chunk = stream.read(end + 1 if end >= 0 else len(block))
        else:
            chunk = stream.read(1)
        if not chunk:
            raise ValueError("unterminated text matrix")
        if chunk.endswith(b"]"):
            content.extend(chunk[:-1])
            break
        content.extend(chunk)
    return content


def _object(stream):
    first = stream.read(1)
    while first and first.isspace():
        first = stream.read(1)
    if first == b"[":
        content = _bracket_content(stream)
        rows = [[float(v) for v in line.split()]
                for line in content.replace(b";", b"\n").split(b"\n") if line.strip()]
        return _native._encode_feature_matrix(rows, False, True, 1)
    token = first + _read_exact(stream, 4)
    if token in (b"\0BCM2", b"\0BCM3"):
        token += _read_exact(stream, 1)
    if token in (b"\0BFM ", b"\0BDM "):
        header = token + _read_exact(stream, 10)
    elif token in (b"\0BCM ", b"\0BCM2 ", b"\0BCM3 "):
        header = token + _read_exact(stream, 16)
    else:
        raise ValueError(f"invalid Kaldi binary matrix token {token!r}")
    return header + _read_exact(stream, _native._feature_payload_size(header))


def _archive_records(stream, read_object=_object):
    while True:
        first = stream.read(1)
        while first and first.isspace():
            first = stream.read(1)
        if not first:
            return
        key = bytearray(first)
        char = stream.read(1)
        while char and not char.isspace():
            key.extend(char)
            char = stream.read(1)
        if not char:
            raise ValueError("truncated archive key")
        yield key.decode(), read_object(stream)


class _Locations:
    """Keep the last offset-indexed archive open while visiting an SCP table."""
    def __init__(self, read_object=_object):
        self.filename = self.stream = None
        self.read_object = read_object

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = self.filename = None

    def get(self, location):
        filename, colon, pos = location.rpartition(":")
        if colon and pos.isascii() and pos.isdecimal():
            if filename != self.filename:
                self.close()
                self.stream = open(filename, "rb")
                self.filename = filename
            self.stream.seek(int(pos))
            return self.read_object(self.stream)
        with _input(location) as stream:
            return self.read_object(stream)


def _objects(rspecifier, read_object=_object):
    kind = rspecifier.partition(":")[0].split(",")[0]
    source, flags = _specifier(rspecifier, kind, {"s", "cs", "o", "p", "t", "b"})
    if kind == "ark":
        with _input(source) as stream:
            yield from _archive_records(stream, read_object)
    elif kind == "scp":
        with ExitStack() as stack:
            listing = stack.enter_context(_input(source))
            locations = _Locations(read_object)
            stack.callback(locations.close)
            for key, location in _records(listing):
                try:
                    obj = locations.get(location)
                except (OSError, ValueError) as exc:
                    if "p" not in flags:
                        raise
                    print(f"Skipping {key}: {exc}", file=sys.stderr)
                    continue
                yield key, obj
    else:
        raise ValueError(f"unsupported matrix table: {rspecifier}")


def iter_matrices(rspecifier):
    """Yield (key, rows) from a matrix archive or an SCP table."""
    for key, object_bytes in _objects(rspecifier):
        yield key, _native._decode_feature_matrix(object_bytes)


@contextmanager
def _output(name):
    if name == "-":
        yield sys.stdout.buffer
    elif name.lstrip().startswith("|"):
        process = subprocess.Popen(name.lstrip()[1:], shell=True, stdin=subprocess.PIPE)
        try:
            with process.stdin as stream:
                yield stream
        finally:
            status = process.wait()
        if status:
            raise OSError(f"output command exited with status {status}: {name}")
    else:
        with open(name, "wb") as stream:
            yield stream


@contextmanager
def _archive_writer(wspecifier):
    dest, flags = _specifier(wspecifier, "ark", {"scp"})
    with ExitStack() as stack:
        index = None
        if "scp" in flags:
            dest, comma, filename = dest.partition(",")
            if not comma or not filename or dest == "-" or dest.lstrip().startswith("|"):
                raise ValueError("ark,scp output requires archive and index filenames")
            index = stack.enter_context(open(filename, "w"))
        archive = stack.enter_context(_output(dest))
        position = 0

        def write(key, object_bytes):
            nonlocal position
            if not key or any(c.isspace() for c in key):
                raise ValueError("invalid archive key")
            label = key.encode() + b" "
            archive.write(label)
            position += len(label)
            archive.write(object_bytes)
            if index is not None:
                index.write(f"{key} {dest}:{position}\n")
            position += len(object_bytes)
        yield write


def _text_matrix(obj):
    rows = _native._decode_feature_matrix(obj)
    if not rows:
        return b" [ ]\n"
    return (" [" + "".join("\n  " + " ".join(f"{x:.7g}" for x in row) + " "
                           for row in rows) + "]\n").encode()


@contextmanager
def _object_table_writer(wspecifier, encode):
    kind = wspecifier.partition(":")[0].split(",")[0]
    dest, flags = _specifier(wspecifier, kind, {"t", "b", "scp"})
    as_text = "t" in flags
    if kind == "scp":
        with _input(dest) as listing:
            targets = dict(_records(listing))

        def write(key, obj):
            if key not in targets:
                raise ValueError(f"no output location for {key}")
            with _output(targets[key]) as stream:
                stream.write(encode(obj, as_text))
        yield write
    elif kind == "ark":
        with _archive_writer(("ark,scp:" if "scp" in flags else "ark:") + dest) as write:
            yield lambda key, obj: write(key, encode(obj, as_text))
    else:
        raise ValueError(f"unsupported output matrix table: {wspecifier}")


def _matrix_archive_writer(wspecifier):
    return _object_table_writer(wspecifier, lambda obj, text: _text_matrix(obj) if text else obj)


@contextmanager
def matrix_writer(wspecifier, *, compress=False, double_precision=False):
    """Yield write(key, rows) for a Kaldi matrix table destination."""
    if compress and double_precision:
        raise ValueError("compressed feature matrices use float32")
    with _matrix_archive_writer(wspecifier) as write_object:
        def write(key, rows):
            write_object(key, _native._encode_feature_matrix(rows, compress, double_precision, 1))
        yield write


def _copy_feats(argv):
    parser = argparse.ArgumentParser(prog="copy-feats", allow_abbrev=False)
    parser.add_argument("--compress", choices=("true", "false"), default="false")
    parser.add_argument("--compression-method", type=int, choices=range(1, 8), default=1)
    parser.add_argument("--write-num-frames")
    parser.add_argument("source")
    parser.add_argument("dest")
    args = parser.parse_args(["--compress=true" if arg == "--compress" else arg for arg in argv])
    done = 0
    with ExitStack() as stack:
        write = stack.enter_context(_matrix_archive_writer(args.dest))
        lengths = None
        if args.write_num_frames:
            name, flags = _specifier(args.write_num_frames, "ark", {"t"})
            if "t" not in flags:
                raise ValueError("expected ark,t: for --write-num-frames")
            lengths = stack.enter_context(_output(name))
        for key, object_bytes in _objects(args.source):
            n, out = _native._copy_feature_matrix(object_bytes, args.compress == "true",
                                                   args.compression_method)
            write(key, out)
            if lengths is not None:
                lengths.write(f"{key} {n}\n".encode())
            done += 1
    if not done:
        raise ValueError("no feature matrices copied")


def _cmvn(argv):
    parser = argparse.ArgumentParser(prog="compute-cmvn-stats", allow_abbrev=False)
    parser.add_argument("--spk2utt")
    parser.add_argument("source")
    parser.add_argument("dest")
    args = parser.parse_args(argv)
    done = 0
    with matrix_writer(args.dest, double_precision=True) as write:
        if args.spk2utt:
            table, _ = _specifier(args.source, "scp", {"p", "s", "cs"})
            with _input(table) as listing:
                index = dict(_records(listing))
            mapping, _ = _specifier(args.spk2utt, "ark", {"t", "s", "cs"})
            locations = _Locations()
            with ExitStack() as stack:
                stack.callback(locations.close)
                speakers = stack.enter_context(_input(mapping))
                for speaker, utts in _records(speakers):
                    stats = _native._CmvnAccumulator()
                    found = False
                    for utt in utts.split():
                        if utt not in index:
                            print(f"Missing features for {utt}", file=sys.stderr)
                            continue
                        stats.accumulate(locations.get(index[utt]))
                        done += 1
                        found = True
                    if found:
                        write(speaker, stats.stats())
        else:
            for utt, data in _objects(args.source):
                stats = _native._CmvnAccumulator()
                stats.accumulate(data)
                write(utt, stats.stats())
                done += 1
    if not done:
        raise ValueError("no features available for CMVN")


def copy_feats():
    try:
        _copy_feats(sys.argv[1:])
    except (ValueError, OSError, OverflowError) as exc:
        sys.exit(f"copy-feats: {exc}")


def compute_cmvn_stats():
    try:
        _cmvn(sys.argv[1:])
    except (ValueError, OSError, OverflowError) as exc:
        sys.exit(f"compute-cmvn-stats: {exc}")
