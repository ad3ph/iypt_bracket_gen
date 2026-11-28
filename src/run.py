from copy import deepcopy
import random
import numpy as np
from src.generator import generate_bracket_list
from src.genetic_generator import random_swap
from src.fast_opt import run_batch, to_list
from .dumper import Dumper
import pickle as pkl

#We are giving weights in order for the 'basic' disturbances in bracket make the partial coefficients equal to nearly 1
CALIBRATION_COEFFICIENTS = dict(
    meets=0.5,
    four_teams_total=2,
    first_roles=1,
    room_visits=1,
    consequent_fours=1
)

#These weights are real weights of importance for every criteria. In parts of 1
WEIGHTS = dict(
    meets=3,
    four_teams_total=3,
    first_roles=0.2,
    room_visits=0.1,
    consequent_fours=0.2
)

MAX_ITER = 10000
DO_SLEEP_REARRANGEMENT = False
REARRANGEMENT_ENTROPY_INCREASE = 1 #... this many random swaps

GENERATE_DATASET_MODE = False

class Bracket:
    def __init__(self, _teams, _fights):
        self.number_of_teams = _teams
        self.number_of_fights = _fights
        self.fights_list = [[] for _ in range(self.number_of_fights)]
        self.number_of_rooms = self.number_of_teams // 3
        self.rooms_list = [i for i in range(self.number_of_rooms)]

        self.teams_list = []
        self.team_names_list = []
        self.fu = 0
        self.as_list = []

    def find_fu(self):
        self.fu = FuMetric(self).fu

    def show_fu_results(self):
        fu = FuMetric(self)
        fu.show_results()

    def print(self):
        print(f'Bracket for {self.number_of_teams} teams and {self.number_of_fights} fights')
        print(f'You will need {self.number_of_rooms} rooms and {self.number_of_teams % 3} four-team fights will happen')
        print(f'Teams participating: {self.team_names_list}')
        for j in range(self.number_of_rooms):
            print(f'\tRoom {j + 1}\t', end='|')
        print()
        for i in range(self.number_of_fights):
            print(f'FIGHT {i+1}:')
            for j in range(self.number_of_rooms):
                print('\t', *self.fights_list[i][j], '\t', end='|')
            print()
        print('Fu = ', self.fu)


    def from_list(self, li):
        self.as_list = li
        *self.fights_list, = li
        self.teams_list = [i for i in range(1, self.number_of_teams+1)]
        self.team_names_list = [chr(i+64) for i in self.teams_list]

class FuMetric:
    def __init__(self, bracket):
        self.fu = None
        self.bracket = bracket
        self.number_of_teams = self.bracket.number_of_teams
        self.meets_number_matrix = None
        self._find_fu()

    def _collect(self):
        """Single pass over the bracket gathering every per-team statistic.

        Equivalent to the original per-criterion loops (which scanned the whole
        bracket once per team / team pair), but O(size of bracket).
        """
        n = self.number_of_teams
        fights = self.bracket.fights_list
        n_fights = len(fights)

        meets = [[0] * n for _ in range(n)]
        four_counts = [0] * n
        first_roles = [[0] * n for _ in range(4)]
        room_visits = [[0] * n for _ in range(self.bracket.number_of_rooms)]
        four_flags = [[0] * n_fights for _ in range(n)]

        for fight_index, fight in enumerate(fights):
            for room_index, room in enumerate(fight):
                # unique teams of the room (1..n) with their first position
                seen = {}
                for pos, team in enumerate(room):
                    if team not in seen and 1 <= team <= n:
                        seen[team] = pos
                idx = [t - 1 for t in seen]
                if len(idx) > 1:
                    for i in idx:
                        row = meets[i]
                        for j in idx:
                            row[j] += 1
                is_four = len(room) == 4
                visits = room_visits[room_index] if seen else None
                for team, pos in seen.items():
                    t = team - 1
                    first_roles[pos][t] += 1
                    visits[t] += 1
                    if is_four:
                        four_counts[t] += 1
                        four_flags[t][fight_index] = 1
        meets = np.array(meets, dtype=np.float64).reshape(n, n)
        np.fill_diagonal(meets, 0)
        return meets, four_counts, first_roles, room_visits, four_flags

    def _compute_coefs(self):
        meets, four_counts, first_roles, room_visits, four_flags = self._collect()
        n = self.number_of_teams

        # meets
        self.meets_number_matrix = meets
        self.meets_coef = np.sum(meets[meets > 1] - 1)

        # four-team fights
        self.four_team_fights_numbers = four_counts
        avg = np.average(four_counts)
        self.four_team_fights_coef = round(np.std(four_counts) / avg, 3) if avg != 0 else 0

        # first roles
        self.first_roles_per_team = first_roles
        self.first_roles_coef = sum(
            max(col) - min(col) for col in zip(*first_roles)
        ) if n else 0

        # room visits
        self.room_visits_per_team = room_visits
        self.room_visits_coef = sum(
            max(col) - min(col) for col in zip(*room_visits)
        ) if n else 0

        # consequent four-team fights
        self.consequent_fours_coef = 0
        if self.bracket.number_of_fights >= 2:
            self.consequent_fours_per_team = [
                sum(1 for a, b in zip(flags, flags[1:]) if a == b == 1)
                for flags in four_flags
            ]
            self.consequent_fours_coef = sum(self.consequent_fours_per_team)

    def _find_fu(self):
        self._compute_coefs()
      
        self.fu = round(self.meets_coef * CALIBRATION_COEFFICIENTS['meets'] * WEIGHTS['meets'] \
                  + self.four_team_fights_coef * CALIBRATION_COEFFICIENTS['four_teams_total'] * WEIGHTS['four_teams_total'] \
                  + self.first_roles_coef * CALIBRATION_COEFFICIENTS['first_roles'] * WEIGHTS['first_roles'] \
                  + self.room_visits_coef * CALIBRATION_COEFFICIENTS['room_visits'] * WEIGHTS['room_visits'] \
                  + self.consequent_fours_coef * CALIBRATION_COEFFICIENTS['consequent_fours'] * WEIGHTS['consequent_fours'], 3)
  
    def show_results(self):
        print('FU METRIC RESULTS')
        print('Meets matrix')
        print(self.meets_number_matrix.astype(int))
        print()
        print('Team           | ', *self.bracket.team_names_list)
        print('4-Team Fights  | ', *self.four_team_fights_numbers)
        print('First reporter | ', *self.first_roles_per_team[0])
        print('First opponent | ', *self.first_roles_per_team[1])
        print('First reviewer | ', *self.first_roles_per_team[2])
        print('First observer | ', *self.first_roles_per_team[3])
        for i in range(len(self.room_visits_per_team)):
            print(f'Room {i+1}         | ', *self.room_visits_per_team[i])
        print('Consequent 4TF | ', *self.consequent_fours_per_team)
        print()
        print('Uncalibrated coefficients:')
        print('Meets = ', self.meets_coef)
        print('Four-Team fights = ', self.four_team_fights_coef)
        print('First roles = ', self.first_roles_coef)
        print('Room visits = ', self.room_visits_coef)
        print('Consequent Four-Team fights = ', self.consequent_fours_coef)
        print()
        print('Calibrated coefficients:')
        print('Meets = ', self.meets_coef * CALIBRATION_COEFFICIENTS['meets'])
        print('Four-Team fights = ', self.four_team_fights_coef * CALIBRATION_COEFFICIENTS['four_teams_total'])
        print('First roles = ', self.first_roles_coef * CALIBRATION_COEFFICIENTS['first_roles'])
        print('Room visits = ', self.room_visits_coef * CALIBRATION_COEFFICIENTS['room_visits'])
        print('Consequent Four-Team fights = ', self.consequent_fours_coef * CALIBRATION_COEFFICIENTS['consequent_fours'])
        print()
        print('Weights are ', WEIGHTS)
        print()        
        print('Fu =', self.fu)
        print()
        print('(coefficients are calibrated such way that a perfect bracket has Fu = 0 and a bracket with one basic disturbance with WEIGHT = 1 has Fu = 1)')

def get_optimized_brackets(t, f, seeds):
    """len(seeds) optimization attempts in parallel threads (fast numba version,
    see src/fast_opt.py). Attempt k is seeded with seeds[k], so results are
    reproducible and don't depend on the number of threads.
    Returns (Fu per attempt as numpy array, best bracket per attempt as int16
    array (n, f, t), room_start, room_size); use fast_opt.to_list to convert."""
    n_kicks = REARRANGEMENT_ENTROPY_INCREASE if DO_SLEEP_REARRANGEMENT else 0
    return run_batch(t, f, seeds, MAX_ITER, n_kicks, CALIBRATION_COEFFICIENTS, WEIGHTS)


def to_bracket(t, f, bracket_list, expected_fu=None):
    """Bracket object with Fu computed by FuMetric (checked against the optimizer)."""
    bracket = Bracket(t, f)
    bracket.from_list(bracket_list)
    bracket.find_fu()
    if expected_fu is not None:
        assert bracket.fu == expected_fu, (bracket.fu, expected_fu)
    return bracket


def get_optimized_bracket(t, f, seed=None):
    """One optimization attempt; returns a Bracket.

    `seed` makes the attempt reproducible."""
    if GENERATE_DATASET_MODE:
        return _get_optimized_bracket_legacy(t, f)

    if seed is None:
        seed = random.randrange(2 ** 31)
    fus, brs, room_start, room_size = get_optimized_brackets(t, f, [seed])
    return to_bracket(t, f, to_list(brs[0], room_start, room_size), fus[0])


def _get_optimized_bracket_legacy(t, f):
    """Original pure-Python loop; kept for GENERATE_DATASET_MODE (dumps every step)."""
    teams_number = t #int(input('Teams:\n'))
    fights_number = f #int(input('Fights:\n'))

    initial_bracket = Bracket(teams_number, fights_number)
    initial_bracket.from_list(generate_bracket_list(teams_number, fights_number))
    initial_bracket.find_fu()

    old_bracket = deepcopy(initial_bracket)
    best_bracket = deepcopy(initial_bracket)
    iter_counter = 0
    dumper = Dumper()

    while True:
        iter_counter += 1
        new_bracket = Bracket(teams_number, fights_number)

        #TODO: add swap code to random_swap, go neural after MAX_ITER is exceeded

        new_bracket.from_list(random_swap(old_bracket.as_list))

        new_bracket.find_fu()

        #with open('log.txt', 'a') as loh:
        #    loh.write(str(new_bracket.fu)+'\n')

        if new_bracket.fu < old_bracket.fu:
            dumper.write_x(old_bracket.as_list)
            dumper.write_y(new_bracket.as_list)
            old_bracket = deepcopy(new_bracket)
            if old_bracket.fu < best_bracket.fu:
                best_bracket = deepcopy(old_bracket)

            if DO_SLEEP_REARRANGEMENT:
                # random swaps accepted unconditionally, then the real Fu
                for _ in range(REARRANGEMENT_ENTROPY_INCREASE):
                    old_bracket.from_list(random_swap(old_bracket.as_list))
                old_bracket.find_fu()
            iter_counter = 0

        if iter_counter > MAX_ITER:
            break

    #print('\nFinal bracket:')
    final_bracket = deepcopy(best_bracket)
    dumper.dump_pkl()
    return final_bracket

if __name__ == '__main__':
    ...