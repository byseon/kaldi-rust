import sys
import unittest

if sys.version_info < (3, 11):
    raise unittest.SkipTest("MFA builds require Python 3.11+")

import tomllib
from pathlib import Path

from tools.build_mfa_wheel import runtime_tag

ROOT = Path(__file__).resolve().parents[1]


class PackagingTests(unittest.TestCase):
    def test_official_mfa_owns_its_command(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        self.assertIn("montreal-forced-aligner==3.4.4", project["optional-dependencies"]["mfa"])
        self.assertNotIn("mfa", project["scripts"])
        self.assertEqual(project["scripts"]["rust-mfa"], "kaldi_rust.mfa_command:main")

    def test_mac_abi_matches_pynini(self):
        for abi in ("cp311", "cp312", "cp313"):
            wheel = Path(f"pynini-2.1.7-{abi}-{abi}-macosx_14_0_arm64.whl")
            self.assertEqual(runtime_tag(wheel), f"{abi}-{abi}-macosx_26_0_arm64")

    def test_no_retagging_other_abis_or_architectures(self):
        for tag in ("cp314-cp314-macosx_14_0_arm64", "cp311-cp312-macosx_14_0_arm64",
                    "cp311-cp311-macosx_14_0_x86_64", "cp312-cp312-macosx_26_0_arm64"):
            with self.assertRaises(ValueError):
                runtime_tag(Path(f"pynini-2.1.7-{tag}.whl"))

class RuntimeMetadataTests(unittest.TestCase):
    def test_release_wheels_have_identical_dependencies(self):
        from email.parser import BytesParser
        from zipfile import ZipFile
        version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"].replace("-alpha.", "a")
        wheels = list((ROOT / 'dist').glob(f'kaldi_rust-{version}-*.whl'))
        self.assertEqual(len(wheels), 5)
        requirements = set()
        for path in wheels:
            with ZipFile(path) as archive:
                metadata = archive.read(f'kaldi_rust-{version}.dist-info/METADATA')
                fields = BytesParser().parsebytes(metadata)
                self.assertIn("g2p-english", fields.get_all("Provides-Extra"))
                self.assertTrue(any("g2p-en" in dep and "g2p-english" in dep for dep in fields.get_all("Requires-Dist")))
                self.assertIn("kaldi_rust/g2p_english.py", archive.namelist())
                requirements.add(tuple(sorted(fields.get_all('Requires-Dist'))))
                self.assertNotIn('montreal_forced_aligner/__init__.py', archive.namelist())
                self.assertEqual('pynini/__init__.py' in archive.namelist(), 'macosx_26' in path.name)
        self.assertEqual(len(requirements), 1)
        self.assertTrue(any("pynini==2.1.7" in dep and "linux" in dep for dep in requirements.pop()))
