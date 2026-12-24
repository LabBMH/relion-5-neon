# SPDX-License-Identifier: GPL-3.0-or-later
# Regression tests for P6-16: safe path handling in neon_tools/*/apply_*_neon.sh scripts.
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

SCRIPTS = [
    ("blush", REPO_ROOT / "neon_tools" / "blush" / "apply_blush_neon.sh", "relion_blush"),
    ("topaz", REPO_ROOT / "neon_tools" / "topaz" / "apply_topaz_neon.sh", "topaz"),
    ("spisonet", REPO_ROOT / "neon_tools" / "spisonet" / "apply_spisonet_neon.sh", "spIsoNet"),
    ("pyem", REPO_ROOT / "neon_tools" / "pyem" / "apply_pyem_neon.sh", "pyem"),
]


class TestApplyNeonScriptsSafety(unittest.TestCase):
    def _make_dummy_upstream(self, root: Path, pkg_name: str) -> Path:
        up = root / f"upstream_{pkg_name}"
        (up / pkg_name).mkdir(parents=True)
        (up / pkg_name / "sentinel.txt").write_text("keep-me\n", encoding="utf-8")
        return up

    def test_refuses_inplace_same_dir_without_destroying_upstream(self) -> None:
        for name, script, pkg in SCRIPTS:
            with self.subTest(script=name):
                with tempfile.TemporaryDirectory() as td:
                    up = self._make_dummy_upstream(Path(td), pkg)
                    proc = subprocess.run(
                        ["bash", str(script), str(up), str(up)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(proc.returncode, 0, f"{name} should refuse OUT==UPSTREAM")
                    self.assertTrue(
                        (up / pkg / "sentinel.txt").is_file(),
                        f"{name} destroyed upstream directory on OUT==UPSTREAM!",
                    )

    def test_refuses_unrelated_nonempty_output_dir(self) -> None:
        for name, script, pkg in SCRIPTS:
            with self.subTest(script=name):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    up = self._make_dummy_upstream(root, pkg)
                    unrelated = root / "user_files"
                    unrelated.mkdir()
                    precious = unrelated / "important_user_data.txt"
                    precious.write_text("do not delete\n", encoding="utf-8")

                    fake_bin = root / "bin"
                    fake_bin.mkdir(exist_ok=True)
                    fake_patch = fake_bin / "patch"
                    fake_patch.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                    fake_patch.chmod(0o755)
                    env = os.environ.copy()
                    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

                    proc = subprocess.run(
                        ["bash", str(script), str(up), str(unrelated)],
                        capture_output=True,
                        text=True,
                        env=env,
                        check=False,
                    )
                    self.assertNotEqual(proc.returncode, 0, f"{name} should refuse unrelated non-empty dir")
                    self.assertIn("unrelated", proc.stderr.lower())
                    self.assertTrue(
                        precious.is_file(),
                        f"{name} deleted unrelated user files in {unrelated}!",
                    )

    def test_refuses_root_and_dot_output_dirs(self) -> None:
        for name, script, pkg in SCRIPTS:
            with self.subTest(script=name):
                with tempfile.TemporaryDirectory() as td:
                    up = self._make_dummy_upstream(Path(td), pkg)
                    for bad in ("/", ".", ".."):
                        proc = subprocess.run(
                            ["bash", str(script), str(up), bad],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertNotEqual(proc.returncode, 0, f"{name} should refuse OUT='{bad}'")

    def test_trailing_slash_does_not_nest_tmp_inside_out_dir(self) -> None:
        # Stub `patch` in PATH so we test the exact staging/swap flow with a trailing slash
        for name, script, pkg in SCRIPTS:
            with self.subTest(script=name):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    up = self._make_dummy_upstream(root, pkg)
                    if name == "spisonet":
                        (up / pkg / "bin").mkdir(parents=True, exist_ok=True)
                        (up / pkg / "bin" / "spisonet.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
                        (up / pkg / "bin" / "relion_wrapper.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
                    out_dir = root / f"out_{name}"
                    out_dir.mkdir()
                    (out_dir / pkg).mkdir()  # simulate existing previous install

                    fake_bin = root / "bin"
                    fake_bin.mkdir(exist_ok=True)
                    fake_patch = fake_bin / "patch"
                    fake_patch.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                    fake_patch.chmod(0o755)

                    env = os.environ.copy()
                    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

                    # Trailing slash previously caused TMP_DIR="${OUT_DIR}.tmp.$$" -> out/.tmp.$$, deleted by rm -rf out/!
                    proc = subprocess.run(
                        ["bash", str(script), str(up), str(out_dir) + "/"],
                        capture_output=True,
                        text=True,
                        env=env,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, f"{name} failed with trailing slash:\n{proc.stderr}")
                    self.assertTrue(
                        (out_dir / pkg / "sentinel.txt").is_file(),
                        f"{name} lost output directory when OUT_DIR had trailing slash!",
                    )
                    self.assertTrue(
                        (out_dir / ".relion_neon_managed").is_file(),
                        f"{name} missing .relion_neon_managed marker",
                    )

    def test_refuses_symlink_target_and_uncreated_nested_upstream_child(self) -> None:
        for name, script, pkg in SCRIPTS:
            with self.subTest(script=name):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    up = self._make_dummy_upstream(root, pkg)
                    sym = root / f"link_{name}"
                    os.symlink(up, sym)

                    proc_sym = subprocess.run(
                        ["bash", str(script), str(up), str(sym)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(proc_sym.returncode, 0, f"{name} should refuse symlink output")
                    self.assertTrue((up / pkg / "sentinel.txt").is_file())

                    nested_new = up / "new_sub" / "out"
                    proc_nested = subprocess.run(
                        ["bash", str(script), str(up), str(nested_new)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(proc_nested.returncode, 0, f"{name} should refuse nested upstream output")
                    self.assertFalse(
                        (up / "new_sub").exists(),
                        f"{name} mutated upstream by creating parent dir before overlap check!",
                    )


if __name__ == "__main__":
    unittest.main()
