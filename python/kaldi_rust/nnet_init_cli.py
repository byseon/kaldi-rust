"""Initialize a raw CPU nnet3 network from a Kaldi config."""
import argparse
import re
import struct

from . import _native
from .cli import _input
from .feature_cli import _output


def _nodes_only(raw):
    binary = raw.startswith(b"\0B")
    data = raw[2:] if binary else raw
    header, blank, body = data.partition(b"\n\n")
    if not blank or not header.startswith(b"<Nnet3> "):
        raise ValueError("invalid raw nnet3 configuration")
    count = b"\x04\0\0\0\0" if binary else b"0"
    if not body.startswith(b"<NumComponents> " + count) or body[len(b"<NumComponents> " + count):].strip() != b"</Nnet3>":
        raise ValueError("extending an existing model currently requires a component-free init.raw")
    return header[len(b"<Nnet3> "):].decode().splitlines()


def _parse(lines):
    nodes, components = {}, {}
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        kind, _, fields = line.partition(" ")
        fields = fields.strip()
        parts = list(re.finditer(r"(?:^|\s+)([\w-]+)=", fields))
        if not parts or parts[0].start() != 0:
            raise ValueError(f"invalid configuration line {line}")
        options = {}
        for i, match in enumerate(parts):
            name = match[1]
            if name in options:
                raise ValueError(f"duplicate setting {name}")
            options[name] = fields[match.end():parts[i+1].start() if i+1 < len(parts) else None].strip()
        name = options.pop("name", "")
        if not name or any(c.isspace() for c in name):
            raise ValueError("invalid nnet3 node or component name")
        if kind == "component":
            components[name] = (options.pop("type"), options)
        elif kind in ("input-node", "component-node", "output-node"):
            if "input" in options:
                line = re.sub(r",\s*", ", ", line)
            if kind == "output-node" and "objective" not in options:
                line += " objective=linear"
            nodes[name] = line
        else:
            raise ValueError(f"unsupported nnet3 declaration {kind}")
    return nodes, components


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nnet3-init")
    parser.add_argument("--binary", choices=("true", "false"), default="true")
    parser.add_argument("--srand", type=int, default=0)
    parser.add_argument("files", nargs="+", metavar="FILE")
    args = parser.parse_args(argv)
    if len(args.files) not in (2, 3) or not 0 <= args.srand < 2**32:
        parser.error("expected [initial.raw] config output and a uint32 seed")
    config, output = args.files[-2:]
    previous = {}
    if len(args.files) == 3:
        with _input(args.files[0]) as stream:
            previous, _ = _parse(_nodes_only(stream.read()))
    with _input(config) as stream:
        nodes, components = _parse(stream.read().decode().splitlines())
    previous = {k: v for k, v in previous.items() if k not in nodes}
    nodes = {**previous, **nodes}
    if not any(line.startswith("output-node ") for line in nodes.values()):
        raise ValueError("missing nnet3 output node")
    binary = args.binary == "true"
    seed = args.srand
    pieces = []
    for name, (kind, options) in components.items():
        data, seed = _native.init_nnet_component(kind, options, seed, binary)
        pieces.extend([b"<ComponentName> ", name.encode(), b" ", data])
        if not binary:
            pieces.append(b"\n")
    with _output(output) as out:
        if binary:
            out.write(b"\0B")
        out.write(("<Nnet3> \n" + "\n".join(nodes.values()) + "\n\n<NumComponents> ").encode())
        out.write(struct.pack("<Bi", 4, len(components)) if binary else f"{len(components)} \n".encode())
        out.writelines(pieces)
        out.write(b"</Nnet3> ")
