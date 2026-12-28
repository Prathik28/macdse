# SPDX-License-Identifier: Apache-2.0
import os, subprocess, sys, unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestDocs(unittest.TestCase):
    def test_docs_match_the_result_files(self):
        """Case-study tables agree with the CSVs, links resolve, versions agree (scripts/check_docs.py)."""
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_docs.py")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
