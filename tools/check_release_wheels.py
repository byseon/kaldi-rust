"""Check that each release wheel ships the reviewed Python code and commands."""
from configparser import ConfigParser
from email.parser import BytesParser
from pathlib import Path
import sys
import tomllib
from zipfile import ZipFile


def check(path, root):
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    version = tomllib.loads((root / "Cargo.toml").read_text())["package"]["version"].replace("-alpha.", "a")
    info = f"kaldi_rust-{version}.dist-info"
    with ZipFile(path) as wheel:
        raw = wheel.read(f"{info}/METADATA")
        fields = BytesParser().parsebytes(raw)
        if (fields["Name"], fields["Version"]) != (project["name"], version):
            raise ValueError(f"{path.name}: package name or version mismatch")
        description = raw.partition(b"\n\n")[2].rstrip(b"\n")
        if description != (root / project["readme"]).read_bytes().rstrip(b"\n"):
            raise ValueError(f"{path.name}: stale PyPI description")
        commands = ConfigParser(interpolation=None)
        commands.optionxform = str
        commands.read_string(wheel.read(f"{info}/entry_points.txt").decode())
        if dict(commands["console_scripts"]) != project["scripts"]:
            raise ValueError(f"{path.name}: console scripts differ from pyproject.toml")
        source = root / "python"
        for module in (source / "kaldi_rust").rglob("*.py"):
            if wheel.read(module.relative_to(source).as_posix()) != module.read_bytes():
                raise ValueError(f"{path.name}: stale {module.name}")
    print(f"Verified {path.name}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    for arg in sys.argv[1:]:
        check(Path(arg), root)
