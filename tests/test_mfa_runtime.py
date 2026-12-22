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
        with patch.object(runtime, 'find_spec', return_value=None):
            with self.assertRaisesRegex(ImportError, r'kaldi-rust\[mfa\]'):
                runtime.activate()

    def test_plain_align_routes_to_rust_corpus_worker(self):
        from kaldi_rust import mfa_command
        with patch.object(runtime, 'activate'), patch('kaldi_rust.mfa_corpus_cli.main', return_value=17) as align:
            self.assertEqual(mfa_command.main(['align', 'audio', 'dict', 'model', 'out']), 17)
            align.assert_called_once_with(['audio', 'dict', 'model', 'out'])

    def test_short_commands_forward_options_to_existing_clis(self):
        from kaldi_rust import mfa_command
        for command, module in (("align-one", "mfa_align"), ("multilingual", "multilingual_align")):
            with self.subTest(command=command), patch(f"kaldi_rust.{module}.main", return_value=12) as run:
                self.assertEqual(mfa_command.main([command, "audio.wav", "--help"]), 12)
                run.assert_called_once_with(["audio.wav", "--help"])

    def test_environment_is_child_only(self):
        before = dict(os.environ)
        env = runtime.child_environment()
        self.assertEqual(dict(os.environ), before)
        self.assertEqual(env.get('PYTHONPATH'), before.get('PYTHONPATH'))
        self.assertEqual(env['PATH'].split(os.pathsep)[0], str(Path(sys.executable).parent))
        self.assertNotIn('/private/prefix/bin', env['PATH'].split(os.pathsep))
        self.assertEqual(env.get('DYLD_LIBRARY_PATH'), before.get('DYLD_LIBRARY_PATH'))

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in (
        'montreal_forced_aligner', '_kalpy', 'pynini', 'pgvector',
    )), 'requires MFA and its native bindings')
    def test_stock_mfa_finds_all_startup_commands_in_the_rust_wheel(self):
        runtime.activate()
        entries = {ep.name: ep.value for ep in distribution("montreal-forced-aligner").entry_points}
        self.assertEqual(entries["mfa"], "montreal_forced_aligner.command_line.mfa:mfa_cli")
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


class SqliteTests(unittest.TestCase):
    def test_import_preserves_csv_fields_and_rolls_back_invalid_rows(self):
        import sqlite3
        from tempfile import TemporaryDirectory
        from kaldi_rust.mfa_sqlite import import_intervals

        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "a b.db"
            words = Path(tmp) / "words.csv"
            phones = Path(tmp) / "phones.csv"
            words.write_text('id,begin,end,utterance_id,word_id,pronunciation_id\n1,0,1,1,2,3\n')
            header = "id,begin,end,phone_goodness,intensity,begin_error,end_error,phone_id,word_interval_id,utterance_id\n"
            phones.write_text(header + "2,0,1,0,,,,4,1,1\n")
            import_intervals(db, words, phones)
            with sqlite3.connect(db) as conn:
                self.assertEqual(conn.execute("select word_id from word_interval_temp").fetchall(), [("2",)])
                self.assertEqual(conn.execute("select intensity from phone_interval_temp").fetchall(), [("",)])
                conn.execute("drop table word_interval_temp")
                conn.execute("drop table phone_interval_temp")
                phones.write_text(header + "3,bad,row\n")
                with self.assertRaises(sqlite3.Error):
                    import_intervals(db, words, phones)
                self.assertEqual(conn.execute("select count(*) from sqlite_master where type='table'").fetchone(), (0,))


if __name__ == '__main__':
    unittest.main()
