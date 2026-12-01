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
    @unittest.skipUnless(sys.version_info >= (3, 11) and os.name == 'posix', 'requires the native archive installer')
    def test_offline_cache_requires_pinned_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / 'packages'
            cache.mkdir()
            package = cache / 'fixture.conda'
            digest = hashlib.sha256(b'expected archive').hexdigest()
            with patch.object(runtime, 'PACKAGES', [(package.name, digest, 'MIT')]):
                with self.assertRaisesRegex(ValueError, 'offline cache'):
                    runtime.prepare(root / 'runtimes', cache, offline=True)
                package.write_bytes(b'damaged')
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    runtime.prepare(root / 'runtimes', cache, offline=True)
            self.assertFalse(any(path.is_dir() for path in (root / 'runtimes').iterdir()))

    def test_environment_is_child_only(self):
        prefix = Path('/private/prefix')
        with patch.dict(os.environ, PYTHONPATH='/existing/python', PATH='/existing/bin'):
            before = dict(os.environ)
            env = runtime.child_environment(prefix)
            self.assertEqual(dict(os.environ), before)
        binding_dir, previous = env['PYTHONPATH'].split(os.pathsep)
        self.assertTrue(Path(binding_dir).is_relative_to(prefix))
        self.assertEqual(previous, '/existing/python')
        self.assertEqual(env['PATH'].split(os.pathsep), [str(Path(sys.executable).parent), '/existing/bin'])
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

    @unittest.skipUnless(importlib.util.find_spec('zstandard') and sys.version_info >= (3, 11)
                         and os.name == 'posix', 'requires the native archive installer and mfa extra')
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
                            tar.addfile(tarfile.TarInfo('lib/libexample.1.dylib'))
                            for binding in ('kalpy', 'pynini', 'pywrapfst'):
                                tar.addfile(tarfile.TarInfo(
                                    f'lib/python3.12/site-packages/_{binding}.cpython-312-darwin.so'
                                ))
                            member = tarfile.TarInfo('lib/libexample.dylib')
                            member.type = tarfile.SYMTYPE
                            member.linkname = link
                            tar.addfile(member)
                    outer.writestr(f'{kind}-{path.stem}.tar.zst', zstandard.ZstdCompressor().compress(stream.getvalue()))

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            package = folder / 'fixture.conda'
            root = folder / 'runtimes'

            def prepare_fixture(link):
                archive(package, link)
                digest = hashlib.sha256(package.read_bytes()).hexdigest()
                with patch.object(runtime, 'PACKAGES', [(package.name, digest, 'MIT')]):
                    return runtime.prepare(root, folder, offline=True)

            with self.assertRaisesRegex(ValueError, 'unsafe link'):
                prepare_fixture('../outside')
            self.assertFalse(any(path.is_dir() for path in root.iterdir()))
            installed = prepare_fixture('libexample.1.dylib')
            self.assertEqual((installed / 'notices/fixture/info/licenses/LICENSE').read_bytes(), b'text')
            self.assertEqual(os.readlink(installed / 'lib/libexample.dylib'), 'libexample.1.dylib')
            self.assertFalse((installed / 'bin').exists())


if __name__ == '__main__':
    unittest.main()
