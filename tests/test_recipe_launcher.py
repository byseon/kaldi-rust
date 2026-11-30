"""Check upstream driver dispatch without downloading a corpus or importing the extension."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


LAUNCHER = Path(__file__).resolve().parents[1] / "tools/kaldi_recipe.py"


class RecipeLauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "src/bin").mkdir(parents=True)
        (self.root / "src/bin/Makefile").touch()
        self.recipe = self.root / "egs/demo/s5"
        self.recipe.mkdir(parents=True)
        (self.recipe / "run_options.sh").write_text(
            'test "$PWD" = "$KALDI_ROOT/egs/demo/s5" || exit 97\n'
            'printf "%s\\n" "$@"\nexit 13\n'
        )

    def launcher(self, *args):
        return subprocess.run([sys.executable, LAUNCHER, "--kaldi-root", self.root, *args],
                              capture_output=True, text=True)

    def test_inventory_includes_cmake_only_executable_and_excludes_test_sources(self):
        from tools.run_mini_librispeech import upstream_tools
        (self.root / "CMakeLists.txt").write_text("add_subdirectory(src/bin)\n")
        directory = self.root / "src/bin"
        (directory / "Makefile").write_text("BINFILES = copy-matrix\n")
        for filename in ("only-cmake.cc", "copy-matrix.cc", "example-test.cc"):
            (directory / filename).touch()
        self.assertEqual(upstream_tools(self.root), {"bin": ["copy-matrix", "only-cmake"]})
        result = self.launcher("commands", "--missing")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("bin\tonly-cmake\tmissing", result.stdout.splitlines())
        self.assertNotIn("copy-matrix", result.stdout)

    def test_alternate_driver_receives_unchanged_arguments_and_returns_status(self):
        self.assertEqual(self.launcher("list").stdout.splitlines(), ["demo/s5"])
        self.assertEqual(self.launcher("list", "demo/s5").stdout.splitlines(), ["run_options.sh"])
        result = self.launcher("reference", "--script", "run_options.sh", "demo/s5",
                               "--", "--audio", "two words", "$(false)")
        self.assertEqual(result.returncode, 13, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["--audio", "two words", "$(false)"])

    def test_missing_default_driver_requires_explicit_selection(self):
        output = self.root / "rust-output"
        result = self.launcher("rust", "demo/s5", "--data", self.root, "--work-dir", output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("select --script", result.stderr)
        self.assertFalse(output.exists())

    def test_bash_syntax_checked_before_any_driver_commands_run(self):
        marker = self.recipe / "started"
        (self.recipe / "run.sh").write_text("touch started\nif\n")
        result = self.launcher("reference", "demo/s5")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(marker.exists())

    def test_private_path_shadows_native_commands_and_preserves_corpus_utilities(self):
        with patch.object(sys, "path", [str(LAUNCHER.parent), *sys.path]):
            import recipe_runtime
        external = self.root / "site-tools"
        external.mkdir()
        for name in ("copy-feats", "corpus-convert"):
            script = external / name
            script.write_text("#!/bin/sh\necho external\n")
            script.chmod(0o755)
        (self.root / "src/bin/Makefile").write_text("BINFILES = copy-feats\n")
        with patch.object(recipe_runtime, "rust_entry_points", return_value=("test", {})):
            _, guard = recipe_runtime.command_paths(self.root, external)
        with patch.object(os, "get_exec_path", return_value=[str(external)]):
            utilities = recipe_runtime.utility_paths(self.root, Path(sys.executable), guard)
        env = {"PATH": f"{guard}:{utilities}"}
        for command in ("copy-feats", str(self.root / "src/bin/copy-feats")):
            result = subprocess.run([command], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 127)
            self.assertEqual(result.stdout, "")
        self.assertEqual((self.root / "missing-commands.log").read_text().splitlines(), ["copy-feats"] * 2)
        self.assertEqual(subprocess.check_output(["corpus-convert"], env=env, text=True), "external\n")
