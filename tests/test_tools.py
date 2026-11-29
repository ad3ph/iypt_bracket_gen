"""Quick checks of the tools on small inputs (few attempts, temporary folders).

Run from the repository root:
    .venv/bin/python -m unittest -v
"""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import check  # noqa: E402
import compare  # noqa: E402
import convert  # noqa: E402
import generate  # noqa: E402
import merge  # noqa: E402
import shifts  # noqa: E402
import table  # noqa: E402
from src import params  # noqa: E402
from src.report import FORMAT, load_dir, load_report, make_report, parse_legacy_txt, render_txt  # noqa: E402


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(list(args))


def gen(out, *args):
    return quiet(generate.main, '--out-dir', str(out), '--attempts', '20', '--seed', '1', *args)


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_params_fingerprint(self):
        # the metric must never change silently: values and fingerprint are pinned here too
        self.assertEqual(params.FU_PARAMS_ID, "fu-v1-728fd7286828")
        self.assertEqual(params._fingerprint(), params.FU_PARAMS_ID)
        with self.assertRaises(TypeError):
            params.WEIGHTS['meets'] = 1

    def test_generate_reports(self):
        paths = gen(self.tmp, '--teams', '6', '9', '--fights', '2', '3')
        self.assertEqual(sorted(p.name for p in paths),
                         ['7t_2f.json', '7t_3f.json', '8t_2f.json', '8t_3f.json'])  # 6, 9 skipped
        for rep in load_dir(self.tmp):  # load_dir recomputes and checks everything
            T, F = rep['T'], rep['F']
            self.assertEqual(rep['format'], FORMAT)
            self.assertEqual(rep['method'], 'genetic')
            self.assertEqual(rep['provenance']['seed'], 1)
            self.assertEqual(rep['fu_params']['id'], params.FU_PARAMS_ID)
            self.assertEqual(len(rep['bracket']), F)
            for fight in rep['bracket']:
                self.assertEqual(sorted(t for room in fight for t in room), list(range(1, T + 1)))
                self.assertEqual(len(fight), T // 3)
            txt = (self.tmp / f"{T}t_{F}f.txt").read_text()
            self.assertEqual(txt, render_txt(rep))
            for part in ("Bracket for", "FU METRIC RESULTS", "Meets matrix",
                         "Consequent 4TF", "Calibrated coefficients:", "Clusters: found"):
                self.assertIn(part, txt)

    def test_keep_3n_and_resume(self):
        gen(self.tmp, '--teams', '9', '--fights', '2', '--keep-3n')
        path = self.tmp / '9t_2f.json'
        before = path.read_text()
        path.write_text(before.replace('"seed": 1', '"seed": 1 '))  # marker: must not be rewritten
        gen(self.tmp, '--teams', '9', '--fights', '2', '--keep-3n')
        self.assertNotEqual(path.read_text(), before)
        gen(self.tmp, '--teams', '9', '--fights', '2', '--keep-3n', '--overwrite')
        self.assertEqual(path.read_text(), before)

    def test_big_matrix_not_summarized(self):
        gen(self.tmp, '--teams', '40', '--fights', '2')
        self.assertNotIn("...", (self.tmp / '40t_2f.txt').read_text())  # 40 x 40 printed fully

    def test_reproducible_with_seed(self):
        gen(self.tmp / 'a', '--teams', '10', '11', '--fights', '4')
        gen(self.tmp / 'b', '--teams', '10', '11', '--fights', '4', '--workers', '1')
        for name in ('10t_4f.json', '11t_4f.txt'):
            self.assertEqual((self.tmp / 'a' / name).read_text(), (self.tmp / 'b' / name).read_text())

    def test_shifts(self):
        quiet(shifts.main, '--teams', '15', '17', '--fights', '4', '--out-dir', str(self.tmp))
        rep, = load_dir(self.tmp)
        self.assertEqual((rep['T'], rep['F'], rep['method'], rep['fu']), (15, 4, 'shifts', 7.5))
        self.assertEqual(len(rep['provenance']['shifts']), 3)

    def test_shifts_repeat_when_not_enough_teams(self):
        # fallback: R = 3 < F = 5, so the 4 shifts per group must be drawn from {1, 2}
        quiet(shifts.main, '--teams', '9', '--fights', '5', '--out-dir', str(self.tmp / 'rep'))
        rep, = load_dir(self.tmp / 'rep')
        self.assertEqual((rep['T'], rep['F'], rep['method']), (9, 5, 'shifts'))
        self.assertEqual(len(rep['provenance']['shifts']), 3)
        for d in rep['provenance']['shifts']:
            self.assertEqual(len(d), 4)
            self.assertTrue(set(d) <= {1, 2})
            self.assertLess(len(set(d)), len(d))  # some shift must repeat

        # old behavior unchanged: R = 3 == F = 3, shifts stay distinct
        quiet(shifts.main, '--teams', '9', '--fights', '3', '--out-dir', str(self.tmp / 'old'))
        old, = load_dir(self.tmp / 'old')
        self.assertEqual((old['T'], old['F'], old['method']), (9, 3, 'shifts'))
        for d in old['provenance']['shifts']:
            self.assertEqual(sorted(d), [1, 2])

        # T = 3 (R = 1) with F > 1 has no nonzero shift, so it is still skipped
        paths = quiet(shifts.main, '--teams', '3', '--fights', '2', '--out-dir', str(self.tmp / 'r1'))
        self.assertEqual(paths, [])
        self.assertFalse((self.tmp / 'r1').exists())

    def test_legacy_txt_roundtrip_convert_merge_compare(self):
        gen(self.tmp / 'g', '--teams', '7', '8', '--fights', '3')
        legacy = self.tmp / 'old.txt'  # old multi-entry layout = concatenated .txt reports
        legacy.write_text((self.tmp / 'g' / '7t_3f.txt').read_text() + (self.tmp / 'g' / '8t_3f.txt').read_text())
        quiet(convert.main, str(legacy), '--out-dir', str(self.tmp / 'c'))
        for name in ('7t_3f.txt', '8t_3f.txt'):
            self.assertEqual((self.tmp / 'c' / name).read_text(), (self.tmp / 'g' / name).read_text())

        # a worse bracket for T = 7 in another dir: merge keeps the better one
        worse = make_report([[[1, 2, 3, 4], [5, 6, 7]]] * 3, "imported")
        (self.tmp / 'w').mkdir()
        (self.tmp / 'w' / '7t_3f.json').write_text(json.dumps(worse))
        quiet(merge.main, str(self.tmp / 'w'), str(self.tmp / 'g'), '--out-dir', str(self.tmp / 'm'))
        merged = {r['T']: r for r in load_dir(self.tmp / 'm')}
        self.assertLess(merged[7]['fu'], worse['fu'])
        self.assertEqual(merged[7]['provenance']['merged_from'], str(self.tmp / 'g'))

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            compare.main([str(legacy), str(self.tmp / 'm')])
        self.assertIn("T = 7, F = 3: Fu same; bracket same", out.getvalue())

    def test_table(self):
        gen(self.tmp / 'g', '--teams', '7', '8', '--fights', '2')
        hist = make_report([[[1, 2, 3, 4], [5, 6, 7]]] * 2, "imported")
        (self.tmp / 'h').mkdir()
        (self.tmp / 'h' / 'year_7t_2f.json').write_text(json.dumps(hist))
        quiet(table.main, str(self.tmp / 'h'), '--vs', str(self.tmp / 'g'), '-o', str(self.tmp / 't.csv'))
        r, = csv.DictReader((self.tmp / 't.csv').read_text().splitlines())
        vs = json.loads((self.tmp / 'g' / '7t_2f.json').read_text())
        self.assertEqual((r['name'], r['T'], r['F'], float(r['fu'])), ('year_7t_2f', '7', '2', hist['fu']))
        self.assertEqual((r['vs_name'], float(r['vs_fu'])), ('7t_2f', vs['fu']))
        self.assertEqual(float(r['meets']), hist['calibrated']['meets'])
        self.assertAlmostEqual(float(r['fu_diff']), hist['fu'] - vs['fu'])

    def test_partial_report_without_fu(self):
        bare = self.tmp / 'iypt1991.json'  # two-team fights: 3 rooms for 7 teams
        bare.write_text(json.dumps([[[1, 4, 7], [2, 5], [3, 6]], [[3, 5, 1], [4, 2], [7, 6]]]))
        quiet(convert.main, str(bare), '--out-dir', str(self.tmp / 'h'), '--prefix-source')
        path = self.tmp / 'h' / 'iypt1991_7t_2f.json'
        rep = load_report(path)
        for key in ('fu', 'fu_params', 'coefficients', 'calibrated', 'per_team'):
            self.assertNotIn(key, rep)
        self.assertIn('3 rooms', rep['fu_error'])
        self.assertEqual((rep['T'], rep['F'], rep['rooms']), (7, 2, 3))
        self.assertEqual((rep['meets_matrix'][0][3], rep['meets_matrix'][0][1]), (1, 0))  # 1-4 met, 1-2 never
        self.assertEqual(quiet(check.main, str(path)), 0)

        # the txt converts back to the same report (apart from its source)
        quiet(convert.main, str(path.with_suffix('.txt')), '--out-dir', str(self.tmp / 'r'))
        back = load_report(self.tmp / 'r' / '7t_2f.json')
        self.assertEqual({**back, 'provenance': None}, {**rep, 'provenance': None})

        # merge skips it, table leaves its Fu empty
        quiet(merge.main, str(self.tmp / 'h'), '--out-dir', str(self.tmp / 'm'))
        self.assertEqual(load_dir(self.tmp / 'm'), [])
        quiet(table.main, str(self.tmp / 'h'), '-o', str(self.tmp / 't.csv'))
        r, = csv.DictReader((self.tmp / 't.csv').read_text().splitlines())
        self.assertEqual((r['fu'], r['meets']), ('', ''))
        self.assertEqual(r['fu_error'], rep['fu_error'])

        rep['fu_error'] = 'edited'  # stored values are checked
        path.write_text(json.dumps(rep))
        self.assertEqual(quiet(check.main, str(path)), 1)

    def test_check_detects_tampering(self):
        gen(self.tmp, '--teams', '7', '--fights', '2')
        path = self.tmp / '7t_2f.json'
        self.assertEqual(quiet(check.main, str(path)), 0)
        rep = json.loads(path.read_text())
        rep['fu'] += 1
        path.write_text(json.dumps(rep))
        self.assertEqual(quiet(check.main, str(path)), 1)

    def test_stated_fu_must_match(self):
        gen(self.tmp, '--teams', '7', '--fights', '2')
        text = (self.tmp / '7t_2f.txt').read_text()
        fu = json.loads((self.tmp / '7t_2f.json').read_text())['fu']
        with self.assertRaises(ValueError):
            parse_legacy_txt(text.replace(f"Fu = {fu} (", "Fu = 0.5 (", 1))


if __name__ == '__main__':
    unittest.main()
