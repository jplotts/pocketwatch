"""Tests for the environment checker.

These run anywhere — no GPU, no cluster. verify_env.py decides
whether a container environment is usable, so these guard against a future edit
quietly turning the architecture check into a no-op.

    python3 -m unittest discover -s tests -v      (or: make test)
"""

from __future__ import annotations

import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import verify_env  # noqa: E402


class TestCheckArchitecture(unittest.TestCase):
    """The check that catches a wrong-architecture image."""

    def test_accepts_x86_64(self):
        self.assertIsNone(verify_env.check_architecture("x86_64"))

    def test_rejects_arm64(self):
        err = verify_env.check_architecture("arm64")
        self.assertIsNotNone(err)
        self.assertIn("arm64", err)
        self.assertIn("x86_64", err)

    def test_rejects_aarch64(self):
        # Linux reports ARM as aarch64, not arm64; both must fail.
        self.assertIsNotNone(verify_env.check_architecture("aarch64"))

    def test_message_explains_the_consequence(self):
        # This message is all a reader sees in a failed Slurm log.
        err = verify_env.check_architecture("arm64")
        self.assertIn("cannot run on the cluster", err)


class TestMainExitCodes(unittest.TestCase):
    """main() must exit non-zero on failure, or Slurm reports a broken run as
    COMPLETED and the error is never noticed."""

    def _run_main(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = verify_env.main(argv)
        return code, buf.getvalue()

    def test_fails_on_this_machine_when_arch_is_wrong(self):
        import platform
        if platform.machine() == verify_env.EXPECTED_ARCH:
            self.skipTest("this machine is x86_64; the failure path needs a non-x86 host")
        code, out = self._run_main(["--cpu-ok"])
        self.assertEqual(code, 1)
        self.assertIn("RESULT: FAILED", out)
        self.assertIn("architecture", out)

    def test_cpu_ok_does_not_excuse_a_bad_architecture(self):
        # --cpu-ok relaxes the GPU checks only. If it also relaxed the
        # architecture check, a bad image would pass locally and fail on the
        # cluster — exactly the trap this script exists to catch.
        import platform
        if platform.machine() == verify_env.EXPECTED_ARCH:
            self.skipTest("this machine is x86_64")
        code, _ = self._run_main(["--cpu-ok"])
        self.assertEqual(code, 1)

    def test_writes_json_record(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "facts.json"
            self._run_main(["--cpu-ok", "--json", str(path)])
            self.assertTrue(path.exists(), "no JSON record written")
            facts = json.loads(path.read_text())
            for key in ("machine", "hostname", "python", "checked_at", "failures"):
                self.assertIn(key, facts)


class TestScriptIsRunnable(unittest.TestCase):
    """It is a container entrypoint, so it must work as a standalone
    process, not only as an import."""

    def test_help_exits_zero(self):
        r = subprocess.run([sys.executable, str(SCRIPTS / "verify_env.py"), "--help"],
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--cpu-ok", r.stdout)


if __name__ == "__main__":
    unittest.main()
