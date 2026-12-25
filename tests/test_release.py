"""Exercise release preparation without a network, credentials or writes to the checkout."""
import sys
import unittest

if sys.version_info < (3, 11):
    raise unittest.SkipTest("Release tooling uses tomllib")

import shutil
import tempfile
from pathlib import Path

from tools import release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in (*release.DOCS, 'Cargo.toml', 'Cargo.lock', 'CHANGELOG.md'):
            dest = self.root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(release.ROOT / name, dest)
        self.old = release.version(self.root)
        self.new = '99.0.0a11'
        self.log = self.root / 'CHANGELOG.md'
        self.log.write_text(self.log.read_text().replace('## Unreleased', '## Unreleased\n\n- Keep ties stable.'))

    def test_prepare_updates_pins_and_keeps_history(self):
        before = self.log.read_text()
        old = release.notes(self.root)
        release.prepare(self.root, self.new)
        self.assertEqual(release.version(self.root), self.new)
        release.check_changes(['Cargo.toml'], before, self.log.read_text())
        with self.assertRaisesRegex(ValueError, 'preserve'):
            release.check_changes(['Cargo.toml'], before, self.log.read_text().replace(old, 'lost'))
        self.assertIn(old, self.log.read_text())
        self.assertIn('Keep ties stable.', release.notes(self.root))
        self.assertNotIn(old, release.notes(self.root))
        self.assertIn('0.1.0a5', (self.root / 'README.md').read_text())
        release.check_docs(self.root)
        with self.assertRaises(ValueError):
            release.prepare(self.root, self.new)

    def test_empty_notes_and_bad_versions_leave_files_alone(self):
        self.log.write_text('## Unreleased\n\n## ' + self.old + ' - 2026-01-01\n\n- Earlier.')
        for value in [self.new, '1.0.0;echo bad', '0.0.1', '1.0.0a01']:
            with self.assertRaises(ValueError):
                release.prepare(self.root, value)
        self.assertEqual(release.version(self.root), self.old)

    def test_stale_example_is_rejected(self):
        path = self.root / 'egs/colab/word_alignment.ipynb'
        path.write_text(path.read_text().replace(self.old, '0.0.1', 1))
        with self.assertRaisesRegex(ValueError, 'word_alignment'):
            release.check_docs(self.root)

    def test_unchanged_notes_do_not_cover_new_source(self):
        old = self.log.read_text()
        with self.assertRaises(ValueError):
            release.check_changes(['src/lib.rs'], old, old)
        release.check_changes(['src/lib.rs'], old, old.replace('Keep ties stable.', 'Fix alignment.'))
        release.check_changes(['docs/mfa.md'], old, old)

    def test_pypi_mismatch_fails(self):
        data = {'urls': [{'filename': 'a.whl', 'digests': {'sha256': '123'}, 'yanked': False}]}
        release.verify_public(data, {'a.whl': '123'})
        with self.assertRaises(ValueError):
            release.verify_public(data, {'a.whl': '456'})
        data['urls'][0]['yanked'] = True
        with self.assertRaises(ValueError):
            release.verify_public(data, {'a.whl': '123'})

    def test_manifest_requires_all_platforms(self):
        directory = self.root / 'dist'
        directory.mkdir(exist_ok=True)
        with self.assertRaises(ValueError):
            release.manifest(self.root)
        for tag in release.TAGS:
            (directory / f'kaldi_rust-{self.old}-{tag}.whl').write_bytes(b'wheel')
        self.assertEqual(len(release.manifest(self.root)), 5)

    def test_github_release_dry_run(self):
        import os
        import subprocess

        # A shim intercepts every GitHub operation, including tag lookup.
        gh = self.root / 'gh'
        gh.write_text("""#!/bin/sh
case "$1 $2" in
    "api "*/git/matching-refs/*) if test "$MODE" != new; then echo "refs/tags/${2##*/}"; fi ;;
    "api "*/commits/*) echo "$MODE" ;;
    "release view") python3 tools/release.py notes ;;
    "release create") echo "$@" ;;
    *) exit 2 ;;
esac
""")
        gh.chmod(0o755)
        for mode in ['new', 'same', 'conflict']:
            env = dict(os.environ, PATH=f'{self.root}:{os.environ["PATH"]}',
                       GITHUB_SHA='same', GH_REPO='example/repo', MODE=mode)
            result = subprocess.run(['bash', 'tools/github_release.sh'], env=env,
                                    cwd=release.ROOT, capture_output=True, text=True)
            if mode == 'conflict':
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Refusing to move', result.stderr)
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                if mode == 'new':
                    self.assertIn(f'create v{self.old} --target same', result.stdout)
                    self.assertEqual('--prerelease' in result.stdout, 'a' in self.old)
                else:
                    self.assertEqual(result.stdout, '')
