#!/usr/bin/env python3
"""Generate brackets with the genetic optimizer (parallel numba, src/fast_opt.py).

For every F in --fights and T in --teams runs --attempts optimization attempts
and writes the best bracket as a report pair <out-dir>/<T>t_<F>f.{json,txt}
(see src/report.py). Multiples of 3 are skipped unless --keep-3n is given
(tools/shifts.py finds exact brackets for them).

Reports are written one by one; pairs already present in --out-dir are skipped,
so an interrupted run is resumed by rerunning the same command (--overwrite
recomputes them).

Default --out-dir: reports/gen_opt_<all|!3n>_<attempts>_<dd.mm.yy>, e.g.
reports/gen_opt_!3n_200k_28.11.26 (all = with multiples of 3, !3n = without).
Quote such names in a shell: '!' starts history expansion in interactive bash.

Examples:
    python tools/generate.py                                    # T = 6..59, F = 2..5
    python tools/generate.py --teams 20 --fights 5 --attempts 1000
    python tools/generate.py --teams 15 30 --fights 4 5 --out-dir 'reports/demo_gen_opt_!3n_1k_29.11.26' --seed 1
"""
import argparse
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numba  # noqa: E402
import numpy as np  # noqa: E402

from src.fast_opt import to_list  # noqa: E402
from src.params import DO_SLEEP_REARRANGEMENT, MAX_ITER, REARRANGEMENT_ENTROPY_INCREASE  # noqa: E402
from src.report import make_report, save_report  # noqa: E402
from src.run import get_optimized_brackets, to_bracket  # noqa: E402

CHUNK = 4096  # attempts per parallel batch


def best_bracket(T, F, attempts, base_seed, nbest):
    """Run `attempts` attempts; returns (best Bracket objects (up to nbest), all Fu)."""
    all_fu = []
    top_fu = np.empty(0)
    top_br = None
    for lo in range(0, attempts, CHUNK):
        seeds = [(base_seed + k) % 2 ** 31 for k in range(lo, min(lo + CHUNK, attempts))]
        fus, brs, room_start, room_size = get_optimized_brackets(T, F, seeds)
        all_fu.extend(fus.tolist())
        cand_fu = np.concatenate([top_fu, fus])
        cand_br = brs if top_br is None else np.concatenate([top_br, brs])
        order = np.argsort(cand_fu, kind='stable')[:nbest]  # earlier attempts first on ties
        top_fu, top_br = cand_fu[order], cand_br[order]
    best = [to_bracket(T, F, to_list(br, room_start, room_size), fu) for fu, br in zip(top_fu, top_br)]
    return best, all_fu


def genetic_report(T, F, attempts, seed, best, all_fu):
    provenance = dict(attempts=attempts, seed=seed,
                      best_fu=[float(b.fu) for b in best],
                      median_fu=float(np.median(all_fu)),
                      max_iter=MAX_ITER,
                      n_kicks=REARRANGEMENT_ENTROPY_INCREASE if DO_SLEEP_REARRANGEMENT else 0)
    return make_report(best[0].as_list, "genetic", provenance, T, F, expected_fu=best[0].fu)


def short_count(n):
    """200000 -> 200k, 1000000 -> 1M, 500 -> 500."""
    if n >= 10 ** 6 and n % 10 ** 6 == 0:
        return f"{n // 10 ** 6}M"
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}k"
    return str(n)


def inclusive_range(values):
    if len(values) not in (1, 2):
        raise SystemExit("--teams / --fights: give one value or MIN MAX")
    return range(values[0], values[-1] + 1)


def main(argv=None):
    par = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    par.add_argument('--teams', type=int, nargs='+', default=[6, 59], metavar='T',
                     help='T or T_MIN T_MAX, inclusive (default: 6 59)')
    par.add_argument('--fights', type=int, nargs='+', default=[2, 5], metavar='F',
                     help='F or F_MIN F_MAX, inclusive (default: 2 5)')
    par.add_argument('--keep-3n', action='store_true', help='also run T divisible by 3')
    par.add_argument('--attempts', type=int, default=200000, help='attempts per (T, F) (default: 200000)')
    par.add_argument('--nbest', type=int, default=5, help='how many best Fu to list (default: 5)')
    par.add_argument('--workers', type=int, default=os.cpu_count(),
                     help='parallel threads (default: all CPU cores)')
    par.add_argument('--seed', type=int, default=None,
                     help='base seed for reproducible runs (default: random)')
    par.add_argument('--out-dir', type=Path, default=None,
                     help='where to write the reports (default: reports/gen_opt_<all|!3n>_<attempts>_<dd.mm.yy>)')
    par.add_argument('--overwrite', action='store_true', help='recompute reports already in --out-dir')
    args = par.parse_args(argv)

    teams, fights = inclusive_range(args.teams), inclusive_range(args.fights)
    out_dir = args.out_dir or ROOT / 'reports' / (f"gen_opt_{'all' if args.keep_3n else '!3n'}_"
                                                   f"{short_count(args.attempts)}_{datetime.now():%d.%m.%y}")
    numba.set_num_threads(min(args.workers, numba.config.NUMBA_NUM_THREADS))
    base_seed = args.seed if args.seed is not None else random.randrange(2 ** 31)
    todo = [(T, F) for F in fights for T in teams if args.keep_3n or T % 3]
    print(f"T = {teams.start}..{teams.stop - 1}{'' if args.keep_3n else ' (3n skipped)'}, "
          f"F = {fights.start}..{fights.stop - 1}, {args.attempts} attempts each, "
          f"{numba.get_num_threads()} threads, base seed {base_seed} -> {out_dir}")
    if not todo:
        print("nothing to do (multiples of 3 are skipped, pass --keep-3n)")

    paths = []
    for T, F in todo:
        path = Path(out_dir) / f"{T}t_{F}f.json"
        if path.exists() and not args.overwrite:
            print(f"F = {F}, T = {T}: {path} exists, skipped")
            paths.append(path)
            continue
        start = time.time()
        best, all_fu = best_bracket(T, F, args.attempts, base_seed, args.nbest)
        paths.append(save_report(genetic_report(T, F, args.attempts, base_seed, best, all_fu), out_dir))
        print(f"F = {F}, T = {T}: Fu = {best[0].fu}  ({time.time() - start:.1f} s)", flush=True)
    print(f"{len(paths)} reports in {out_dir}")
    return paths


if __name__ == '__main__':
    main()
