#!/usr/bin/env python3
"""Reports as a CSV table: one row per report, Fu and its calibrated parts.

Columns: name, T, F, rooms, fu, the calibrated (not weighted) coefficients
meets, four_teams_total, first_roles, room_visits, consequent_fours,
then method, attempts, seed, source, fu_error (why there is no Fu, for
reports of brackets the metric cannot evaluate; their Fu columns are empty).

With --vs DIR every row also gets vs_name, vs_fu, vs_<coefficient> and
fu_diff (= fu - vs_fu) of the report in DIR with the same (T, F); empty when
DIR has none. E.g. real IYPT brackets against the best generated ones.

Every report is recomputed and checked while loading (like tools/check.py).

Examples:
    python tools/table.py reports/final_merged_29.11.26 -o merged.csv
    python tools/table.py reports/iypt_history --vs reports/final_merged_29.11.26 -o history_vs_merged.csv
    python tools/table.py 'reports/final_gen_opt_!3n_200k_28.11.26' reports/final_gen_shifts_3n_unrestricted_28.11.26   # CSV to stdout
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report import COEF_KEYS, is_report_file, load_report, natural_key  # noqa: E402

BASE = ["name", "T", "F", "rooms", "fu", *COEF_KEYS, "method", "attempts", "seed", "source", "fu_error"]
VS = ["vs_name", "vs_fu", *(f"vs_{k}" for k in COEF_KEYS), "fu_diff"]


def iter_reports(paths):
    """(path, report) for report files and all report files in directories."""
    for path in map(Path, paths):
        files = sorted(path.glob("*.json"), key=natural_key) if path.is_dir() else [path]
        for p in files:
            if is_report_file(p):
                yield p, load_report(p)
            elif not path.is_dir():
                raise SystemExit(f"not a report file: {p}")


def row(path, rep):
    prov = rep["provenance"]
    return {"name": path.stem, "T": rep["T"], "F": rep["F"], "rooms": rep["rooms"], "fu": rep.get("fu", ""),
            **rep.get("calibrated", dict.fromkeys(COEF_KEYS, "")), "method": rep["method"],
            "attempts": prov.get("attempts", ""), "seed": prov.get("seed", ""),
            "source": prov.get("source", str(path.parent)), "fu_error": rep.get("fu_error", "")}


def main(argv=None):
    par = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    par.add_argument('paths', nargs='+', help='report directories or report .json files')
    par.add_argument('--vs', type=Path, metavar='DIR', help='report directory to compare every row with')
    par.add_argument('-o', '--output', type=Path, help='CSV file to write (default: stdout)')
    args = par.parse_args(argv)

    vs = {}
    if args.vs:
        if not args.vs.is_dir():
            raise SystemExit(f"not a directory: {args.vs}")
        for path, rep in iter_reports([args.vs]):
            if "fu" not in rep:
                continue
            key = (rep["T"], rep["F"])
            if key in vs:
                print(f"--vs: T = {key[0]}, F = {key[1]} found twice ({vs[key][0].name}, {path.name}), "
                      f"using the lower Fu", file=sys.stderr)
                if rep["fu"] >= vs[key][1]["fu"]:
                    continue
            vs[key] = (path, rep)

    rows = []
    for path, rep in iter_reports(args.paths):
        r = row(path, rep)
        if args.vs:
            r.update(dict.fromkeys(VS, ""))
            if (match := vs.get((rep["T"], rep["F"]))) is not None:
                vs_path, vs_rep = match
                r.update(vs_name=vs_path.stem, vs_fu=vs_rep["fu"],
                         fu_diff=round(rep["fu"] - vs_rep["fu"], 3) if "fu" in rep else "",
                         **{f"vs_{k}": vs_rep["calibrated"][k] for k in COEF_KEYS})
        rows.append(r)

    out = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(out, fieldnames=BASE + (VS if args.vs else []))
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            out.close()
    if args.output:
        matched = sum(1 for r in rows if r.get("vs_name"))
        print(f"{len(rows)} rows written to {args.output}"
              + (f" ({matched} matched in {args.vs})" if args.vs else ""), file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
