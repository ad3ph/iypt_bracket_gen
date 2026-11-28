from src.run import get_optimized_brackets, to_bracket
from src.fast_opt import to_list
from progress.bar import IncrementalBar as Bar
from io import StringIO
import os
import random
import sys

import argparse as ar
import numba
import numpy as np

ATTEMPTS = 100000
NBEST = 5
CHUNK = 4096  # attempts per parallel batch (progress bar step)


def write_results(path, TEAMS, FIGHTS, attempts, fu_list, best_brackets_list):
    best_fu_list = [x.fu for x in best_brackets_list]

    with open(path, 'w') as results:
        results.write(f'TOURNAMENT BRACKETS for {TEAMS} teams and {FIGHTS} fights\n')
        results.write(f'Performed {attempts} genetic optimization attempts\n')
        results.write(f'Fu for every found bracket: {fu_list}\n')
        results.write(f'Best {NBEST} Fu are: {best_fu_list}\n')
        results.write(f'Following are best brackets with their short stats\n\n')

        for bracket_index, bracket in enumerate(best_brackets_list):
            if bracket_index == 0:
                results.write('Recommended bracket:\n')

            bracket_list = bracket.as_list
            for i, fight in enumerate(bracket_list):
                results.write(f'Fight {i+1}:\n')
                for j, room in enumerate(fight):
                    results.write(f'Room {j+1}: {room}\n')

            results.write(f'Fu = {bracket.fu}\n')

            buffer = StringIO()
            sys.stdout = buffer

            bracket.show_fu_results()

            print_output = buffer.getvalue()
            sys.stdout = sys.__stdout__

            results.write(print_output)

            results.write('________________\n\n')
        results.write('\nFINISHED\n')


if __name__ == '__main__':
    par = ar.ArgumentParser()
    par.add_argument('n_teams', type=int)
    par.add_argument('n_fights', type=int)
    par.add_argument('--attempts', type=int, default=ATTEMPTS)
    par.add_argument('--workers', type=int, default=os.cpu_count(),
                     help='parallel threads (default: all CPU cores)')
    par.add_argument('--seed', type=int, default=None,
                     help='base seed for reproducible runs (default: random)')
    args = par.parse_args()

    TEAMS = args.n_teams
    FIGHTS = args.n_fights
    attempts = args.attempts
    numba.set_num_threads(min(args.workers, numba.config.NUMBA_NUM_THREADS))

    print(f"performing {attempts} attempts to optimize brackets for {TEAMS} teams and {FIGHTS} fights "
          f"on {numba.get_num_threads()} threads")

    base_seed = args.seed if args.seed is not None else random.randrange(2 ** 31)
    path = f'results_{TEAMS}t_{FIGHTS}f.txt'

    progress_bar = Bar(max=attempts)
    all_fu = []
    top_fu = np.empty(0)
    top_br = None
    for lo in range(0, attempts, CHUNK):
        seeds = [(base_seed + k) % 2 ** 31 for k in range(lo, min(lo + CHUNK, attempts))]
        fus, brs, room_start, room_size = get_optimized_brackets(TEAMS, FIGHTS, seeds)
        all_fu.extend(fus.tolist())

        # keep the NBEST lowest Fu (earlier attempts first on ties)
        cand_fu = np.concatenate([top_fu, fus])
        cand_br = brs if top_br is None else np.concatenate([top_br, brs])
        order = np.argsort(cand_fu, kind='stable')[:NBEST]
        top_fu, top_br = cand_fu[order], cand_br[order]
        progress_bar.next(len(seeds))
    progress_bar.finish()

    best_brackets_list = [to_bracket(TEAMS, FIGHTS, to_list(br, room_start, room_size), fu)
                          for fu, br in zip(top_fu, top_br)]
    write_results(path, TEAMS, FIGHTS, attempts, all_fu, best_brackets_list)
    print(f'Results saved to {path}')
