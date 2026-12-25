"""Prepare and verify kaldi-rust releases. Requires Python 3.11+."""
import argparse
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
# Match current installation instructions, leaving historical measurements alone.
DOCS = (
    'README.md', 'dist/README.md', 'docs/mfa.md', 'docs/recipes.md',
    'docs/kaldi-commands.md', 'docs/licensing.md', 'docs/transcript-alignment.md',
    'egs/colab/README.md', 'egs/colab/word_alignment.ipynb',
    'egs/gop_speechocean762/README.md', 'egs/gop_speechocean762/STAGE14.md',
    'tools/README.md', '.github/workflows/README.md', '.github/workflows/mfa-compatibility.yml',
)
NUMBER = r'(?:0|[1-9][0-9]*)'
VERSION = rf'{NUMBER}\.{NUMBER}\.{NUMBER}(?:a[1-9][0-9]*)?'
CURRENT = re.compile(
    rf'(?P<prefix>kaldi-rust(?:\[[\w,-]+\])?==|For (?={VERSION} (?:install |the workflow))|MFA runtime |Version (?={VERSION} installs )|'
    rf'kaldi-rust (?={VERSION}: )|The (?={VERSION} core wheels)|^(?={VERSION} 기본 wheel))'
    rf'(?P<version>{VERSION})(?![\w.])', re.M)
LOCK = re.compile(r'(?m)(^name = "kaldi-rust"\nversion = ")([^"]+)"')
TAGS = ['cp310-abi3-macosx_11_0_arm64', 'cp310-abi3-manylinux_2_28_x86_64',
        *(f'cp{abi}-cp{abi}-macosx_26_0_arm64' for abi in (311, 312, 313))]


def version(root):
    cargo = tomllib.loads((root / 'Cargo.toml').read_text())['package']['version']
    value = cargo.replace('-alpha.', 'a')
    if not re.fullmatch(VERSION, value):
        raise ValueError(f'unsupported version {cargo}')
    return value


def order(value):
    if not re.fullmatch(VERSION, value):
        raise ValueError(f'expected a version like 0.1.0a11 or 0.1.0, got {value}')
    base, _, alpha = value.partition('a')
    return (*map(int, base.split('.')), not alpha, int(alpha or 0))


def sections(text):
    parts = re.split(r'^## (.+)$', text, flags=re.M)
    if parts[1:2] != ['Unreleased'] or parts[1::2].count('Unreleased') != 1:
        raise ValueError('expected one leading Unreleased section')
    return list(zip(parts[1::2], (body.strip() for body in parts[2::2])))


def notes(root):
    entries = sections((root / 'CHANGELOG.md').read_text())
    if len(entries) < 2:
        raise ValueError('missing version notes')
    heading, body = entries[1]
    value, _, day = heading.partition(' - ')
    date.fromisoformat(day)
    if value != version(root) or not re.search(r'^- \S', body, re.M):
        raise ValueError('latest changelog entry must describe the Cargo version')
    versions = [key.split(' - ')[0] for key, _ in entries[1:] if key != 'Early development']
    if versions != sorted(set(versions), key=order, reverse=True):
        raise ValueError('duplicate or out-of-order release notes')
    return body


def check_changes(paths, before, after):
    previous, current = sections(before), sections(after)
    previous_version = previous[1][0].split(' - ')[0]
    current_version = current[1][0].split(' - ')[0]
    if previous_version != current_version:
        if order(current_version) <= order(previous_version) or current[2:] != previous[1:]:
            raise ValueError('a new release must preserve existing changelog entries')
        return
    package_change = any(
        (p.startswith(('src/', 'python/kaldi_rust/')) and p.endswith(('.rs', '.py')))
        or p in ('Cargo.toml', 'pyproject.toml') for p in paths
    )
    if package_change and (current[0][1] == previous[0][1] or not re.search(r'^- \S', current[0][1], re.M)):
        raise ValueError('describe the change under Unreleased in CHANGELOG.md')


def check_docs(root):
    value = version(root)
    notes(root)
    locked = [p['version'] for p in tomllib.loads((root / 'Cargo.lock').read_text())['package']
              if p['name'] == 'kaldi-rust']
    if locked != [value.replace('a', '-alpha.')]:
        raise ValueError('Cargo.lock version mismatch')
    for name in DOCS:
        text = (root / name).read_text()
        if name.endswith('.ipynb'):
            json.loads(text)
        pins = [m['version'] for m in CURRENT.finditer(text)]
        if not pins or set(pins) != {value}:
            raise ValueError(f'{name}: expected {value}, found {pins}')


def prepare(root, new):
    old = version(root)
    if order(new) <= order(old):
        raise ValueError('version must increase')
    check_docs(root)
    log = (root / 'CHANGELOG.md').read_text()
    pending = sections(log)[0][1]
    if not re.search(r'^- \S', pending, re.M):
        raise ValueError('add a bullet under Unreleased before preparing a release')
    today = datetime.now(timezone.utc).date()
    header, rest = log.split('## Unreleased\n', 1)
    previous = rest[rest.index('\n## '):].lstrip()
    updates = {'CHANGELOG.md': (
        f'{header}## Unreleased\n\n## {new} - {today}\n\n{pending}\n\n'
        f'[PyPI](https://pypi.org/project/kaldi-rust/{new}/)\n\n{previous}')}
    cargo = new.replace('a', '-alpha.')
    updates['Cargo.toml'] = (root / 'Cargo.toml').read_text().replace(
        f'version = "{old.replace("a", "-alpha.")}"', f'version = "{cargo}"', 1)
    updates['Cargo.lock'] = LOCK.sub(lambda m: m[1] + cargo + '"', (root / 'Cargo.lock').read_text())
    for name in DOCS:
        updates[name] = CURRENT.sub(lambda m: m['prefix'] + new, (root / name).read_text())
    for name, text in updates.items():
        (root / name).write_text(text)
    check_docs(root)


def manifest(root):
    value = version(root)
    directory = root / 'dist'
    names = sorted(f'kaldi_rust-{value}-{tag}.whl' for tag in TAGS)
    if sorted(p.name for p in directory.glob(f'kaldi_rust-{value}-*.whl')) != names:
        raise ValueError(f'dist must contain exactly the five expected wheels for {value}')
    result = {}
    for name in names:
        with (directory / name).open('rb') as wheel:
            result[name] = hashlib.file_digest(wheel, 'sha256').hexdigest()
    return result


def verify_public(data, expected):
    files = data['urls']
    if len(files) != len(expected) or {
        f['filename']: f['digests']['sha256'] for f in files if not f['yanked']
    } != expected:
        raise ValueError('public PyPI files differ from the release manifest')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='cmd', required=True)
    commands.add_parser('prepare').add_argument('version')
    commands.add_parser('check').add_argument('--base')
    for cmd in ['manifest', 'notes', 'version', 'verify-public']:
        commands.add_parser(cmd)
    args = parser.parse_args()
    if args.cmd == 'prepare':
        prepare(ROOT, args.version)
        return
    if args.cmd == 'version':
        print(version(ROOT))
        return
    check_docs(ROOT)
    if args.cmd == 'notes':
        print(notes(ROOT))
        return
    files = manifest(ROOT)
    path = ROOT / 'dist/SHA256SUMS'
    sums = ''.join(f'{digest}  {name}\n' for name, digest in files.items())
    if args.cmd == 'manifest':
        path.write_text(sums)
        return
    if path.read_text() != sums:
        raise ValueError('run python tools/release.py manifest after staging verified wheels')
    if args.cmd == 'verify-public':
        with urlopen(f'https://pypi.org/pypi/kaldi-rust/{version(ROOT)}/json', timeout=30) as response:
            verify_public(json.load(response), files)
    elif args.base:
        base = git('merge-base', args.base, 'HEAD').strip()
        paths = git('diff', '--name-only', base, 'HEAD').splitlines()
        if 'dist/SHA256SUMS' in paths:
            import sys
            subprocess.run([sys.executable, 'tools/check_release_wheels.py',
                            *(f'dist/{name}' for name in files)], cwd=ROOT, check=True)
        if git('ls-tree', '--name-only', base, 'CHANGELOG.md').strip():
            check_changes(paths, git('show', f'{base}:CHANGELOG.md'), (ROOT / 'CHANGELOG.md').read_text())


if __name__ == '__main__':
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
