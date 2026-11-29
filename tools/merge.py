#!/usr/bin/env python3
"""Merge report directories: keep the best (lowest Fu) bracket for every (T, F).

On equal Fu the directory given first wins. Reports without Fu are skipped. The chosen report is copied
unchanged (same header, provenance) plus provenance.merged_from = its
directory. A table of all candidates is printed.

Examples:
    python tools/merge.py 'reports/final_gen_opt_!3n_200k_28.11.26' reports/final_gen_shifts_3n_unrestricted_28.11.26 --out-dir reports/final_merged_29.11.26
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report import load_dir, save_report  # noqa: E402


def main(argv=None):
    par = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    par.add_argument('dirs', nargs='+', type=Path, help='report directories, in order of preference on ties')
    par.add_argument('--out-dir', type=Path, required=True, help='where to write the merged reports')
    args = par.parse_args(argv)
    if any(d.resolve() == args.out_dir.resolve() for d in args.dirs):
        raise SystemExit("--out-dir must differ from the inputs")

    candidates = {}  # (F, T) -> [(dir, report or None)]
    for d in args.dirs:
        if not d.is_dir():
            raise SystemExit(f"not a directory: {d}")
        for rep in load_dir(d):
            if "fu" not in rep:
                print(f"{d.name}: T = {rep['T']}, F = {rep['F']} has no Fu, skipped", file=sys.stderr)
                continue
            candidates.setdefault((rep["F"], rep["T"]), []).append((d, rep))

    names = [d.name for d in args.dirs]
    width = max(10, *map(len, names))
    print("  F   T  " + "".join(f"{n:>{width}}" for n in names) + "   best from")
    for (F, T), cands in sorted(candidates.items()):
        best_dir, best = min(cands, key=lambda c: c[1]["fu"])  # min keeps the first on ties
        by_dir = {d: r["fu"] for d, r in cands}
        row = "".join(f"{str(by_dir.get(d, '-')):>{width}}" for d in args.dirs)
        print(f"{F:>3} {T:>3}  {row}   {best_dir.name}")
        rep = dict(best, provenance={**best["provenance"], "merged_from": str(best_dir)})
        save_report(rep, args.out_dir)
    print(f"{len(candidates)} reports written to {args.out_dir}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
