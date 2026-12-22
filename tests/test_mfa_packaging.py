import sys
import unittest

if sys.version_info < (3, 11):
    raise unittest.SkipTest("MFA builds require Python 3.11+")

import tomllib
from pathlib import Path

from tools.build_mfa_wheel import runtime_tag

ROOT = Path(__file__).resolve().parents[1]


class PackagingTests(unittest.TestCase):
    def test_extra_requires_runtime(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        self.assertEqual(project["optional-dependencies"]["mfa"], ["kaldi-rust-mfa==0.1.0a7"])
        self.assertEqual(project["scripts"]["mfa"], "kaldi_rust.mfa_command:main")

    def test_mac_abi_matches_pynini(self):
        for abi in ("cp311", "cp312", "cp313"):
            wheel = Path(f"pynini-2.1.7-{abi}-{abi}-macosx_14_0_arm64.whl")
            self.assertEqual(runtime_tag(wheel), f"{abi}-{abi}-macosx_26_0_arm64")

    def test_no_retagging_other_abis_or_architectures(self):
        for tag in ("cp314-cp314-macosx_14_0_arm64", "cp311-cp312-macosx_14_0_arm64",
                    "cp311-cp311-macosx_14_0_x86_64", "cp312-cp312-macosx_26_0_arm64"):
            with self.assertRaises(ValueError):
                runtime_tag(Path(f"pynini-2.1.7-{tag}.whl"))

    def test_linux_uses_external_pynini(self):
        self.assertEqual(runtime_tag(None), "py3-none-manylinux_2_28_x86_64")


class SqliteTests(unittest.TestCase):
    def test_import_preserves_csv_fields_and_rolls_back_invalid_rows(self):
        import sqlite3
        from tempfile import TemporaryDirectory
        from tools.mfa_sqlite import import_intervals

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


class RuntimeMetadataTests(unittest.TestCase):
    def test_universal_lock_uses_external_pynini_only_on_linux(self):
        from email.parser import BytesParser
        from zipfile import ZipFile
        wheels = list((ROOT / 'dist').glob('kaldi_rust_mfa-0.1.0a7-*.whl'))
        self.assertEqual(len(wheels), 4)
        requirements = set()
        for path in wheels:
            with ZipFile(path) as archive:
                metadata = archive.read('kaldi_rust_mfa-0.1.0a7.dist-info/METADATA')
                fields = BytesParser().parsebytes(metadata)
                requirements.add(tuple(sorted(fields.get_all('Requires-Dist'))))
        self.assertEqual(len(requirements), 1)
        self.assertIn("pynini==2.1.7; sys_platform == 'linux'", requirements.pop())
