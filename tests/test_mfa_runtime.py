import importlib.util
from importlib.metadata import distribution
import os
import shutil
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from kaldi_rust import mfa_runtime as runtime


class RuntimeTests(unittest.TestCase):
    def test_missing_runtime_reports_install_target(self):
        with patch.object(runtime, '_vendor', return_value=None), patch.object(runtime, 'find_spec', return_value=None):
            with self.assertRaisesRegex(ImportError, r'kaldi-rust\[mfa\]'):
                runtime.activate()

    def test_plain_align_routes_to_rust_corpus_worker(self):
        from kaldi_rust import mfa_command
        with patch.object(runtime, 'activate'), patch('kaldi_rust.mfa_corpus_cli.main', return_value=17) as align:
            self.assertEqual(mfa_command.main(['align', 'audio', 'dict', 'model', 'out']), 17)
            align.assert_called_once_with(['audio', 'dict', 'model', 'out'])

    def test_environment_is_child_only(self):
        before = dict(os.environ)
        env = runtime.child_environment(Path('/private/prefix'))
        self.assertEqual(dict(os.environ), before)
        self.assertEqual(env['PYTHONPATH'].split(os.pathsep)[0], '/private/prefix')
        self.assertEqual(env['PATH'].split(os.pathsep)[0], str(Path(sys.executable).parent))
        self.assertNotIn('/private/prefix/bin', env['PATH'].split(os.pathsep))
        self.assertEqual(env.get('DYLD_LIBRARY_PATH'), before.get('DYLD_LIBRARY_PATH'))

    @unittest.skipUnless(runtime._vendor() or all(importlib.util.find_spec(p) for p in (
        'montreal_forced_aligner', '_kalpy', 'pynini', 'pgvector',
    )), 'requires MFA and its native bindings')
    def test_stock_mfa_finds_all_startup_commands_in_the_rust_wheel(self):
        self.addCleanup(setattr, sys, 'path', sys.path.copy())
        runtime.activate()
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


if __name__ == '__main__':
    unittest.main()
