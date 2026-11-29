# iypt_bracket_gen
Bracket generator for IYPT. Intellectual Genetic Optimization Algorithm

## Quick start
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.14
.venv/bin/python tools/generate.py --teams 20 --fights 5 --attempts 1000 --out-dir reports/try
.venv/bin/python tools/check.py reports/try/20t_5f.json
```

## Tools
Every tool is a plain script in `tools/`, run from the repo root as
`.venv/bin/python tools/<name>.py ...`; `--help` shows all options and examples.

| tool | what it does | example |
|---|---|---|
| `generate.py` | genetic optimizer, best bracket for every (T, F); skips 3k unless `--keep-3k`; resumable | `tools/generate.py --teams 6 59 --fights 2 5 --out-dir reports/run1` |
| `shifts.py` | exact search over "shift" brackets, T divisible by 3 | `tools/shifts.py --teams 15 42 --fights 5` |
| `check.py` | evaluate brackets, print the Fu report, verify stored values (exit 1 on mismatch) | `tools/check.py reports/best --short` |
| `convert.py` | old outputs / bare bracket json → reports | `tools/convert.py compare_outputs/final_*.txt --out-dir reports/final` |
| `merge.py` | best (lowest Fu) report for every (T, F) out of several dirs | `tools/merge.py reports/final reports/shifts_yunosov --out-dir reports/best` |
| `table.py` | reports → CSV (Fu + calibrated coefficients per row); `--vs DIR` adds the same-(T, F) report of DIR, e.g. history vs generated | `tools/table.py reports/iypt_history --vs reports/best -o history_vs_best.csv` |
| `compare.py` | per (T, F): same Fu? same bracket up to renaming of teams (and rooms)? | `tools/compare.py reports/genetic_local reports/genetic_serge` |

Tests: `.venv/bin/python -m unittest -v`. Docker (full `generate.py` run on a server):
`docker compose up --build -d`, reports appear in `./results`.

## Brackets report
One file pair per (T, F) in a report directory: `<T>t_<F>f.json` (machine-readable,
the source of truth) and `<T>t_<F>f.txt` (rendered from it; the same layout as the old
`output_genetic_*.txt` entries, so concatenated .txt files are the old format).
The json holds `T, F, rooms, fu, bracket, method` (`genetic` / `shifts` / `imported`),
`provenance` (attempts, seed, best Fu, median Fu, shifts, source, ...), `fu_params`,
`coefficients`, `calibrated`, `per_team` statistics, `clusters` and `meets_matrix`;
see the docstring of [src/report.py](src/report.py) for every field.
Everything derived from the bracket is recomputed and checked whenever a report is loaded.

`reports/` holds the existing results converted to this format (originals are untouched):

| dir | from |
|---|---|
| `best` | `merge.py final shifts_yunosov`: best known bracket for every (T, F) |
| `final` | `compare_outputs/final_*.txt` |
| `genetic_local`, `genetic_serge` | `compare_outputs/{local,serge}/` |
| `genetic_utils` | `utils/output_genetic_*.txt` |
| `shifts_yunosov` | `utils/5f_*_yunosov_shifts.txt` |
| `iypt_new_brackets` | `brackets_history/iypt_new_brackets/results_*.txt` (old `main.py` runs) |
| `iypt_history` | `brackets_history/iypt_brackets_all_years/` (real IYPT brackets; 1988, 1989, 1991, 2020 cannot be evaluated) |

## Fu parameters
The calibration coefficients and weights are defined **only** in [src/params.py](src/params.py).
They are frozen and fingerprinted: editing them without updating `FU_PARAMS_ID` makes every
tool fail at start, and every report stores the fingerprint, so `check.py` rejects reports
computed with other parameters.

`legacy/` keeps superseded scripts (old `main.py`, pure-Python generator and swap); they are not maintained.

# Definitions
A bracket is a table of teams participating in each room and in each physics fight.
Here's an example of a bracket for 10 teams and two physics fights (imaginary teams are called Alpha, Beta, ...).

| PF | Room A               | Room B          | Room C              |
|----|----------------------|-----------------|---------------------|
| 1  | Alpha, Beta, Gamma   | Epsilon, Nu, Mu | Delta, Xi, Chi, Phi |
| 2  | Gamma, Nu, Xi, Alpha | Chi, Beta, Mu   | Delta, Epsilon, Phi |

The brackets are regularized by the Rules of the Tournament, stating that:
- 3 or 4 teams may participate in a fight
- The first role in a fight depends on the position in this fight's bracket: Reporter, Opponent, Reviewer in 3 teams fight; if the fourth team is present, they start their fight with Observer role.
- In one PF (in one row), team have to appear once and only once (obviously)

We are trying to generate the most optimal brackets, fulfilling the following criteria as much as possible, in the order of decreasing importance:
1. A: Any two teams should never see each other twice in the whole tournament
2. B: Teams should never participate in four-team fights (because this is tiring)
3. C: Teams should always have their first roles different in all fights (a team's strategy depends heavily on their first role)
4. D: Teams should play in each physical room only once (due to different air & temp conditions, projector quality, convenience etc.)
4. E: Teams should never play two consequent four team fights (c'mon, guys are tired!)
5. F: There are sets of teams never playing with each other (the organizers then are able to regularize Drawing Lots procedure, making conflicted teams (one school or one country) never meet)

In program, a team is represented as an integer.
The representation of a bracket in code is a Bracket class wrapper around a nested list. Here's an example, representing a bracket for 10 teams and two physics fights.
```python
[
        [[1, 2, 5], [7, 3, 9], [8, 6, 4, 10]],
        [[5, 3, 6, 1], [4, 2, 9], [8, 7, 10]]
]
```

# Main metric - Fu coefficient
The Fu coefficient (pronounced as 'foo', from Russian _фу_ - _yuk_, an expression of disgust) is introduced as a metric for a bracket showing how bad the bracket is in fulfilling the optimization criteria.
## Calculation method
:triangular_flag_on_post: **Status**: criteria A, B, C, D, E are supported currently.

<...>

## Code implementation
<...>

# Investigated algorithms of generating an optimal bracket
## Genetic optimizer with randomized start
:triangular_flag_on_post: **Status**: in use

Upon the request "make X attempts of optimization with a maximum depth of Y" the program repeats the single optimization run X times. The resulting brackets from each run, along with corresponding matrices and Fu, are outputted as a response.
In a single optimization run, the program generates A as a random bracket, then cycles the following:
1. Makes a random permutation in A;
2. Compares the Fu of the new bracket with the Fu of the unmodified A. If the Fu has decreased, then the new bracket becomes A, otherwise A remains the unmodified one.

The cycle repeats until Y permutations are attempted without changing Fu. 

_Parameters and recommended values: <...>_

### Sleep-like rearrangement
:triangular_flag_on_post: **Status**: implemented, off by default (`DO_SLEEP_REARRANGEMENT` in src/params.py)

Every Z repetitions of previous algorithm's cycle, T random permutations are additionally performed. This increases the probability of finding the global minimum of Fu, but increases the execution time.

_Parameters and recommended values: <...>_
