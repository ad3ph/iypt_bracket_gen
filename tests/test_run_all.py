"""Quick checks of run_all.py on small ranges (few attempts, temporary folder).

Run from the repository root:
    .venv/bin/python -m unittest tests.test_run_all -v
"""
import ast
import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path

from run_all import main
from src.run import Bracket
from utils.check_clusters import check_bracket


def run(tmp, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return main(['--out-dir', str(tmp), '--attempts', '20', '--seed', '1', *args])


def entries(path):
    return [e for e in path.read_text().split("=" * 80 + "\n\n") if e.strip()]


class RunAllTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_files_and_entries(self):
        paths = run(self.tmp, '--teams', '6', '9', '--fights', '2', '3')
        self.assertEqual([p.name for p in paths],
                         ['output_genetic_6--9_2f.txt', 'output_genetic_6--9_3f.txt'])
        for F, path in zip((2, 3), paths):
            es = entries(path)
            self.assertEqual(len(es), 4)  # T = 6, 7, 8, 9
            for T, e in zip(range(6, 10), es):
                self.assertTrue(e.startswith(f"T = {T}, F = {F}\n"))
                for part in ("Bracket for", "FU METRIC RESULTS", "Meets matrix",
                             "Consequent 4TF", "Calibrated coefficients:", "Clusters: found"):
                    self.assertIn(part, e)

                # the stored bracket is valid and its Fu / clusters are what the entry says
                bracket = ast.literal_eval(re.search(r"^bracket = (.*)$", e, re.M).group(1))
                self.assertEqual(len(bracket), F)
                for fight in bracket:
                    self.assertEqual(sorted(t for room in fight for t in room), list(range(1, T + 1)))
                    self.assertEqual(len(fight), T // 3)
                br = Bracket(T, F)
                br.from_list(bracket)
                br.find_fu()
                fu = float(re.search(r"^Fu = ([\d.]+)", e, re.M).group(1))
                self.assertEqual(float(br.fu), fu)
                n_clusters = int(re.search(r"Clusters: found (\d+) clusters", e).group(1))
                self.assertEqual(n_clusters, len(check_bracket(bracket, F, T)))

    def test_big_matrix_not_summarized(self):
        path, = run(self.tmp, '--teams', '40', '40', '--fights', '2', '2')
        self.assertNotIn("...", path.read_text())  # 40 x 40 meets matrix printed fully

    def test_reproducible_with_seed(self):
        a = run(self.tmp / 'a', '--teams', '10', '12', '--fights', '4', '4')[0].read_text()
        b = run(self.tmp / 'b', '--teams', '10', '12', '--fights', '4', '4', '--workers', '1')[0].read_text()
        self.assertEqual(a, b)


if __name__ == '__main__':
    unittest.main()
