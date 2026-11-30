import hashlib
import importlib.util
from importlib.metadata import distribution
import io
import os
import shutil
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from kaldi_rust import mfa_runtime as runtime


class RuntimeTests(unittest.TestCase):
    def test_offline_cache_requires_pinned_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            payload = b'cached archive'
            checksum = hashlib.sha256(payload).hexdigest()
            filename = 'test.conda'
            if sys.version_info < (3, 11):
                self.skipTest('runtime needs CPython 3.12')
            with self.assertRaisesRegex(ValueError, 'offline cache'):
                runtime._verified_package(cache, filename, checksum, True)
            package = cache / filename
            package.write_bytes(payload)
            self.assertEqual(runtime._verified_package(cache, filename, checksum, True), package)
            package.write_bytes(b'incorrect')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                runtime._verified_package(cache, filename, checksum, True)

    def test_environment_is_child_only(self):
        before = dict(os.environ)
        env = runtime.child_environment(Path('/private/prefix'))
        self.assertEqual(dict(os.environ), before)
        self.assertEqual(env['PYTHONPATH'].split(os.pathsep)[0], '/private/prefix/' + str(runtime.SITE))
        self.assertEqual(env['PATH'].split(os.pathsep)[0], str(Path(sys.executable).parent))
        self.assertNotIn('/private/prefix/bin', env['PATH'].split(os.pathsep))
        self.assertEqual(env.get('DYLD_LIBRARY_PATH'), before.get('DYLD_LIBRARY_PATH'))

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in (
        'montreal_forced_aligner', '_kalpy', 'pynini', 'pgvector',
    )), 'requires MFA and its native bindings')
    def test_stock_mfa_finds_all_startup_commands_in_the_rust_wheel(self):
        from montreal_forced_aligner import config
        from montreal_forced_aligner.utils import canary_kaldi_bins, check_third_party

        bin_dir = Path(sys.executable).parent
        commands = {ep.name: ep.value for ep in distribution('kaldi-rust').entry_points
                    if ep.group == 'console_scripts'}
        with patch.dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.defpath), \
                patch.object(config, 'USE_POSTGRES', False):
            for command in ['fstcompile', *canary_kaldi_bins]:
                self.assertTrue(commands[command].startswith('kaldi_rust.'), command)
                self.assertEqual(Path(shutil.which(command)).parent, bin_dir, command)
            check_third_party()

    @unittest.skipUnless(importlib.util.find_spec('zstandard'), 'requires the mfa extra')
    def test_extraction_preserves_notices_and_rejects_links_outside_prefix(self):
        import zstandard

        def archive(path, link):
            with zipfile.ZipFile(path, 'w') as outer:
                for kind in ('info', 'pkg'):
                    stream = io.BytesIO()
                    with tarfile.open(fileobj=stream, mode='w') as tar:
                        if kind == 'info':
                            member = tarfile.TarInfo('info/licenses/LICENSE')
                            member.size = 4
                            tar.addfile(member, io.BytesIO(b'text'))
                        else:
                            executable = tarfile.TarInfo('bin/fstcompile')
                            executable.mode = 0o755
                            tar.addfile(executable)
                            member = tarfile.TarInfo('lib/libexample.dylib')
                            member.type = tarfile.SYMTYPE
                            member.linkname = link
                            tar.addfile(member)
                    outer.writestr(f'{kind}-{path.stem}.tar.zst', zstandard.ZstdCompressor().compress(stream.getvalue()))

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            package = folder / 'fixture.conda'
            archive(package, '../outside')
            with self.assertRaisesRegex(ValueError, 'unsafe link'):
                runtime._extract(package, folder / 'bad')
            self.assertFalse((folder / 'bad/lib/libexample.dylib').is_symlink())
            archive(package, 'libexample.1.dylib')
            runtime._extract(package, folder / 'good')
            self.assertEqual((folder / 'good/notices/fixture/info/licenses/LICENSE').read_bytes(), b'text')
            self.assertEqual(os.readlink(folder / 'good/lib/libexample.dylib'), 'libexample.1.dylib')
            self.assertFalse((folder / 'good/bin').exists())


if __name__ == '__main__':
    unittest.main()
