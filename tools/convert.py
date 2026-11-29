#!/usr/bin/env python3
"""Convert brackets from any supported file into report pairs <T>t_<F>f.{json,txt}.

Inputs (files or directories, never modified):
  * old multi-entry .txt outputs (output_genetic_*.txt, *_shifts.txt);
    the Fu written in them must match the recomputed one;
  * old main.py results_<T>t_<F>f.txt (their recommended bracket);
  * bare bracket .json files (a nested list), e.g. real brackets iypt<year>.json;
  * report .json files (to re-render their .txt).

The same (T, F) found twice keeps the lower Fu (the first one on ties).
Brackets that cannot be evaluated (e.g. historical ones with more rooms than
T // 3) are skipped with a warning.

Examples:
    python tools/convert.py old/output_genetic_6--59_*f.txt --out-dir 'reports/gen_opt_!3n_200k_28.11.26'
    python tools/convert.py iypt_brackets_all_years/ --out-dir reports/iypt_history --prefix-source

Sources that are no longer in the repo can be read from git: every report in
reports/ was converted from commit b381fb1, its provenance.source is
"b381fb1:<path>" and `git show b381fb1:<path>` prints the original.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report import ReportError, load_any, natural_key, save_report  # noqa: E402


def iter_inputs(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted((p for p in path.iterdir() if p.suffix in (".txt", ".json")), key=natural_key)
        else:
            yield path


def main(argv=None):
    par = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    par.add_argument('paths', nargs='+', help='input files or directories')
    par.add_argument('--out-dir', type=Path, required=True, help='where to write the reports')
    par.add_argument('--prefix-source', action='store_true',
                     help='name outputs <source name>_<T>t_<F>f (keeps e.g. every year apart)')
    args = par.parse_args(argv)

    if any(Path(p).resolve() == args.out_dir.resolve() for p in args.paths):
        raise SystemExit("--out-dir must differ from the inputs")

    chosen, skipped = {}, 0
    for path in iter_inputs(args.paths):
        try:
            reports = load_any(path)
        except (ReportError, ValueError, SyntaxError) as exc:
            print(f"skipped {path}: {exc}", file=sys.stderr)
            skipped += 1
            continue
        if not reports:
            print(f"skipped {path}: no brackets found", file=sys.stderr)
            skipped += 1
            continue
        prefix = f"{path.stem}_" if args.prefix_source else ""
        for rep in reports:
            key = (prefix, rep["T"], rep["F"])
            old = chosen.get(key)
            if old is not None:
                print(f"T = {rep['T']}, F = {rep['F']} found again in {path} "
                      f"(Fu {rep['fu']} vs {old[0]['fu']}), keeping the lower one")
                if rep["fu"] >= old[0]["fu"]:
                    continue
            chosen[key] = (rep, prefix)

    for rep, prefix in chosen.values():
        save_report(rep, args.out_dir, prefix)
    print(f"{len(chosen)} reports written to {args.out_dir}" + (f", {skipped} inputs skipped" if skipped else ""))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
