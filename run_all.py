"""Genetic optimization for every team count and fight count.

For every F in --fights and T in --teams, runs --attempts optimization attempts
(parallel threads, see src/fast_opt.py) and writes the best bracket in the same
format as utils/output_* : the bracket as a list, the table-like bracket, the
full Fu report and the check_clusters.py result.

One file per fight count: <out-dir>/output_genetic_<T_min>--<T_max>_<F>f.txt,
written entry by entry (completed entries survive an interrupted run).

Usage:
    .venv/bin/python run_all.py                      # T = 6..59, F = 2..5
    .venv/bin/python run_all.py --teams 15 20 --fights 4 5 --attempts 1000
"""
import argparse
import contextlib
import io
import os
import random
import sys
import time
from pathlib import Path

import numba
import numpy as np

from src.fast_opt import to_list
from src.run import get_optimized_brackets, to_bracket
from utils.check_clusters import check_bracket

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


def entry_text(T, F, attempts, seed, best, all_fu):
    """One result entry, same layout as utils/output_*."""
    br = best[0]
    out = io.StringIO()
    out.write(f"T = {T}, F = {F}\n")
    out.write(f"Fu = {br.fu} (best of {attempts} genetic attempts, seed {seed}; "
              f"best {len(best)} Fu: {[float(b.fu) for b in best]}; "
              f"median Fu: {float(np.median(all_fu))})\n")
    out.write(f"bracket = {br.as_list}\n\n")

    # table-like bracket + full Fu report, without numpy's "..." summarizing
    with contextlib.redirect_stdout(out), \
            np.printoptions(threshold=sys.maxsize, linewidth=sys.maxsize):
        br.print()
        print()
        br.show_fu_results()
    out.write("\n")

    # teams that never play each other (check_clusters.py)
    clusters = check_bracket(br.as_list, F, T)
    cl_report = [", ".join(str(t) for t in x) + f" ({len(x)} teams)" for x in clusters]
    out.write(f"Clusters: found {len(clusters)} clusters: {'; '.join(cl_report)}\n")
    out.write("=" * 80 + "\n\n")
    return out.getvalue()


def main(argv=None):
    par = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    par.add_argument('--teams', type=int, nargs=2, default=[6, 59], metavar=('MIN', 'MAX'),
                     help='team counts, inclusive (default: 6 59)')
    par.add_argument('--fights', type=int, nargs=2, default=[3, 5], metavar=('MIN', 'MAX'),
                     help='fight counts, inclusive (default: 3 5)')
    par.add_argument('--attempts', type=int, default=100000, help='attempts per (T, F) (default: 100000)')
    par.add_argument('--nbest', type=int, default=5, help='how many best Fu to list (default: 5)')
    par.add_argument('--workers', type=int, default=os.cpu_count(),
                     help='parallel threads (default: all CPU cores)')
    par.add_argument('--seed', type=int, default=None,
                     help='base seed for reproducible runs (default: random)')
    par.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'utils',
                     help='where to write the output files (default: utils/)')
    args = par.parse_args(argv)

    numba.set_num_threads(min(args.workers, numba.config.NUMBA_NUM_THREADS))
    base_seed = args.seed if args.seed is not None else random.randrange(2 ** 31)
    t_min, t_max = args.teams
    f_min, f_max = args.fights
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"T = {t_min}..{t_max} (3k excluded), F = {f_min}..{f_max}, {args.attempts} attempts each, "
          f"{numba.get_num_threads()} threads, base seed {base_seed}")

    paths = []
    for F in range(f_min, f_max + 1):
        path = args.out_dir / f"output_genetic_{t_min}--{t_max}_{F}f.txt"
        paths.append(path)
        with open(path, 'w') as out:
            for T in range(t_min, t_max + 1):
                if T % 3 == 0: continue
                start = time.time()
                best, all_fu = best_bracket(T, F, args.attempts, base_seed, args.nbest)
                out.write(entry_text(T, F, args.attempts, base_seed, best, all_fu))
                out.flush()
                print(f"F = {F}, T = {T}: Fu = {best[0].fu}  ({time.time() - start:.1f} s)", flush=True)
    print("Results saved to", *paths, sep="\n  ")
    return paths


if __name__ == '__main__':
    main()
