#!/usr/bin/env python3
"""Evaluate brackets: print the Fu report and verify stored values.

Accepts report .json files (src/report.py), bare bracket .json files (a nested
list like [[[1, 2, 3], [4, 5, 6, 7]], ...]), old multi-entry .txt outputs, and
directories (all report .json inside). Every stored Fu / statistic is
recomputed; any mismatch, or a report made with different Fu parameters,
is an error (exit code 1).

Examples:
    python tools/check.py reports/final_merged_29.11.26/20t_5f.json     # full text report
    python tools/check.py reports/final_merged_29.11.26 --short         # one line per bracket
    python tools/check.py my_bracket.json --json                 # full json report to stdout
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report import ReportError, dumps, is_report_file, load_any, natural_key, render_txt  # noqa: E402


def iter_inputs(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from (p for p in sorted(path.glob("*.json"), key=natural_key) if is_report_file(p))
        else:
            yield path


def main(argv=None):
    par = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    par.add_argument('paths', nargs='+', help='report / bracket files or report directories')
    out = par.add_mutually_exclusive_group()
    out.add_argument('--short', action='store_true', help='one summary line per bracket')
    out.add_argument('--json', action='store_true', help='print the full json report(s)')
    args = par.parse_args(argv)

    errors = 0
    for path in iter_inputs(args.paths):
        try:
            reports = load_any(path)
        except (ReportError, OSError, ValueError, SyntaxError) as exc:
            print(f"ERROR {exc}", file=sys.stderr)
            errors += 1
            continue
        for rep in reports:
            if args.short:
                cl = rep["clusters"]
                fu = rep['fu'] if 'fu' in rep else f"n/a ({rep['fu_error']})"
                print(f"{path}: T = {rep['T']}, F = {rep['F']}, Fu = {fu}, {rep['method']}, "
                      f"clusters {[len(c) for c in cl]}  OK")
            elif args.json:
                print(dumps(rep), end="")
            else:
                print(render_txt(rep), end="")
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
