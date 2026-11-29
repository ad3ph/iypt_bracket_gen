"""Exhaustive search over "shift" brackets.

Teams are split into 3 groups of R = T // 3 teams.  In fight 0 team k of every
group plays in room k; in fight f >= 1 team k of group g plays in room
(k + D_g[f-1]) % R, where D_g is a sequence of F-1 shifts from `allowed`.
`allowed` is {1, ..., R-1} (shift 0 is never used). When R >= F each D_g is a
permutation of `allowed` (all shifts distinct); when R < F there are not enough
distinct shifts, so the same shift is allowed to repeat.

Instead of building and scoring all len(perms)**3 brackets one by one, the Fu
metric is decomposed exactly:
  * a team's room in every fight depends only on its own group's shifts, so
    room-visit statistics depend only on that group's shifts;
  * whether two teams meet depends only on the two groups' shifts, so the
    meets excess is a sum of per-group-pair terms;
  * every room always holds exactly one team of each group (shifts are
    bijections within a group), so all rooms have 3 teams and team positions
    are fixed -> four-team, consequent-four and first-role terms are constant.
Small tables (perms x perms and perms) are computed with numpy, then an exact
branch-and-bound search finds the best combo without building the full
(perms, perms, perms) cube, so memory stays ~O(perms**2).
"""
import argparse
import sys
from datetime import datetime
from itertools import permutations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import tqdm  # noqa: E402

from src.params import CALIBRATION_COEFFICIENTS, WEIGHTS  # noqa: E402
from src.report import make_report, save_report  # noqa: E402
from src.run import Bracket, FuMetric  # noqa: E402


def build_list(Ds, T, F):
    """Bracket as nested lists, exactly like the original construction."""
    R = T // 3
    br_list = [[[] for __ in range(R)] for _ in range(F)]
    for t in range(T):
        br_list[0][t % R].append(t + 1)
    for fight_num, x in enumerate(zip(*Ds)):
        for t in range(T):
            shift = x[t // R]
            br_list[fight_num + 1][(t % R + shift) % R].append(t + 1)
    return br_list


def rotate_roles(br_list, T, F):
    R = T // 3
    rot_br_list = [[[-1, -1, -1] for __ in range(R)] for _ in range(F)]
    for f in range(F):
        role_shift = f % 3
        for room_idx, room_teams in enumerate(br_list[f]):
            for team_idx, team_name in enumerate(room_teams):
                rot_br_list[f][room_idx][(team_idx + role_shift) % 3] = team_name
    return rot_br_list


def solve(T, F):
    """Best shift bracket for T teams and F fights.

    Shift values are taken from {1, ..., R-1} (never 0). When R >= F each group
    uses a permutation of distinct shifts; when R < F shifts may repeat.
    """
    R = T // 3  # rooms == teams per group
    assert T % 3 == 0, "shift construction needs T divisible by 3"
    allowed = range(1, R)  # shift 0 is never used

    # D_g is a permutation of `allowed` when there are enough distinct shifts
    # (R >= F); otherwise the same shifts are allowed to repeat.
    n_shifts = F - 1
    if n_shifts <= len(allowed):
        perms = np.array(list(permutations(allowed, n_shifts)), dtype=np.int64)  # (P, F-1)
    else:
        perms = np.array(list(product(allowed, repeat=n_shifts)), dtype=np.int64)
    P = len(perms)

    # rooms[p, f, k]: room of team k of a group using permutation p in fight f
    k = np.arange(R)
    shifts = np.concatenate([np.zeros((P, 1), dtype=np.int64), perms], axis=1)  # (P, F)
    rooms = (k[None, None, :] + shifts[:, :, None]) % R  # (P, F, R)

    # --- room visits: per-group term V[p] = sum over its teams of (max - min) visits
    visits = (rooms[:, :, :, None] == np.arange(R)).sum(axis=1)  # (P, team k, room)
    V = (visits.max(axis=2) - visits.min(axis=2)).sum(axis=1)  # (P,)

    # --- meets: within-group term W[p] and between-groups term M[p, q]
    # (counted over ordered pairs, like the full meets matrix)
    same = (rooms[:, :, :, None] == rooms[:, :, None, :]).sum(axis=1)  # (P, R, R)
    same[:, k, k] = 0
    W = np.clip(same - 1, 0, None).sum(axis=(1, 2))  # (P,)
    del same, visits

    # Team k of group a and team l of group b meet in fight f iff
    # l - k == s_a[f] - s_b[f] (mod R). For each difference d there are R such
    # (k, l) pairs, so the excess over ordered pairs is 2 * R * (F - #distinct diffs).
    M_DTYPE = np.int16 if 2 * R * F < 2 ** 15 else np.int32
    M = np.empty((P, P), dtype=M_DTYPE)
    CHUNK = max(1, 2 ** 23 // P)  # rows per chunk, ~8M pairs
    sh = [(shifts[:, f] % R).astype(np.int16) for f in range(F)]
    for lo in range(0, P, CHUNK):
        hi = min(lo + CHUNK, P)
        # M is symmetric: compute columns j >= lo only and mirror the block.
        # d[f][i, j] = s_i[f] - s_j[f] (mod R) for rows i of the chunk
        d = [(sh[f][lo:hi, None] - sh[f][None, lo:]) % R for f in range(F)]
        repeats = np.zeros(d[0].shape, dtype=np.int16)  # fights whose diff appeared earlier
        for f in range(1, F):
            seen = d[f] == d[0]
            for g in range(1, f):
                seen |= d[f] == d[g]
            repeats += seen
        M[lo:hi, lo:] = 2 * R * repeats  # F - #distinct == #repeats
        M[hi:, lo:hi] = M[lo:hi, hi:].T
    del d, repeats, seen

    # --- constant terms, taken from a real evaluation of one bracket
    ref = Bracket(T, F)
    ref.from_list(build_list((perms[0], perms[0], perms[0]), T, F))
    assert all(len(room) == 3 for fight in ref.fights_list for room in fight)
    ref_fu = FuMetric(ref)

    # --- search score. It leaves out first roles: they are not optimized here (roles
    # are set afterwards by rotate_roles) and only count in the final Fu of the bracket.
    C, Wt = CALIBRATION_COEFFICIENTS, WEIGHTS


    def score(meets_coef, room_coef):
        return np.round(np.asarray(meets_coef, dtype=np.float64) * C['meets'] * Wt['meets']
                        + ref_fu.four_team_fights_coef * C['four_teams_total'] * Wt['four_teams_total']
                        + room_coef * C['room_visits'] * Wt['room_visits']
                        + ref_fu.consequent_fours_coef * C['consequent_fours'] * Wt['consequent_fours'], 3)


    # --- exact branch-and-bound search for the first (in itertools.product order)
    # combo with the lowest score. The score is symmetric in the three groups, so the
    # lexicographically first optimum always has a <= b <= c: only those are visited.
    # score() is non-decreasing in both coefficients, so lower bounds on them give a
    # lower bound on the score; a branch is skipped when that bound can't beat `best`
    # (ties lose to the earlier combo anyway).
    B_CHUNK = max(1, 2 ** 22 // P)  # b-rows evaluated at once, ~4M entries
    W_min, V_min, M_min = W.min(), V.min(), M.min()
    WM_min = np.concatenate([(W[None, :] + M[lo:lo + B_CHUNK]).min(axis=1)  # min_c (W[c] + M[a, c])
                             for lo in range(0, P, B_CHUNK)])
    global_lb = score(3 * W_min + 3 * M_min, 3 * V_min)

    best, best_abc = np.inf, None
    for a in tqdm.tqdm(range(P), desc=f"T={T}: searching brackets"):
        if best <= global_lb:
            break  # the lowest possible score is reached; nothing later can beat it
        bs = np.arange(a, P)
        Mab = M[a, a:].astype(np.int64)
        part_m = W[a] + W[a:] + Mab  # meets of pairs (a, b) + their own W terms
        part_r = V[a] + V[a:]
        lb = score(part_m + W_min + WM_min[a] + M_min, part_r + V_min)
        bs, part_m, part_r = bs[lb < best], part_m[lb < best], part_r[lb < best]
        Mac = M[a].astype(np.int64)
        for lo in range(0, len(bs), B_CHUNK):
            b_blk = bs[lo:lo + B_CHUNK]
            meets = part_m[lo:lo + B_CHUNK, None] + (W + Mac)[None, :] + M[b_blk]
            room = part_r[lo:lo + B_CHUNK, None] + V[None, :]
            val = score(meets, room)
            val[np.arange(P)[None, :] < b_blk[:, None]] = np.inf  # keep c >= b
            i = np.argmin(val)  # row-major: first (b, c) in lexicographic order
            if val.flat[i] < best:
                bi, c = divmod(i, P)
                best, best_abc = val.flat[i], (a, int(b_blk[bi]), int(c))
            if best <= global_lb:
                break

    a, b, c = best_abc
    D1, D2, D3 = (perms[i].tolist() for i in best_abc)
    print(f"T={T}, P={P}, search score={best}")

    bracket_list = rotate_roles(build_list((D1, D2, D3), T, F), T, F)
    br = Bracket(T, F)
    br.from_list(bracket_list)
    br.find_fu()  # final Fu, including first roles

    # rotating roles keeps rooms, so every term except first roles must match the search
    br_fu = FuMetric(br)
    assert br_fu.meets_coef == W[a] + W[b] + W[c] + int(M[a, b]) + int(M[a, c]) + int(M[b, c])
    assert br_fu.room_visits_coef == V[a] + V[b] + V[c]
    assert br_fu.four_team_fights_coef == ref_fu.four_team_fights_coef
    assert br_fu.consequent_fours_coef == ref_fu.consequent_fours_coef
    return dict(T=T, F=F, fu=br.fu, search_score=best, shifts=(D1, D2, D3), bracket=bracket_list)


def main(argv=None):
    par = argparse.ArgumentParser(description=__doc__ + """
Writes one report pair <out-dir>/<T>t_<F>f.{json,txt} per T (see src/report.py).
T not divisible by 3 is skipped. P = (R-1)! / (R-F)! for R >= F (distinct
shifts), otherwise P = (R-1)**(F-1) (shifts may repeat); memory grows like P**2.

Default --out-dir: reports/gen_shifts_3n_<dd.mm.yy>.

Examples:
    python tools/shifts.py --teams 15 42 --fights 5
    python tools/shifts.py --teams 54 57 --fights 5 --out-dir reports/final_gen_shifts_3n_unrestricted_28.11.26
""", formatter_class=argparse.RawDescriptionHelpFormatter)
    par.add_argument('--teams', type=int, nargs='+', required=True, metavar='T',
                     help='T or T_MIN T_MAX, inclusive; only multiples of 3 are used')
    par.add_argument('--fights', type=int, nargs='+', default=[5], metavar='F',
                     help='F or F_MIN F_MAX, inclusive (default: 5)')
    par.add_argument('--out-dir', type=Path, default=None,
                     help='where to write the reports (default: reports/gen_shifts_3n_<dd.mm.yy>)')
    par.add_argument('--overwrite', action='store_true', help='recompute reports already in --out-dir')
    args = par.parse_args(argv)
    if len(args.teams) > 2 or len(args.fights) > 2:
        raise SystemExit("--teams / --fights: give one value or MIN MAX")
    args.out_dir = args.out_dir or ROOT / 'reports' / f"gen_shifts_3n_{datetime.now():%d.%m.%y}"

    paths = []
    for F in range(args.fights[0], args.fights[-1] + 1):
        for T in range(args.teams[0], args.teams[-1] + 1):
            if T % 3:
                continue
            if T // 3 == 1 and F > 1:
                print(f"T = {T}, F = {F}: only one room and shift 0 is not allowed, skipped")
                continue
            path = args.out_dir / f"{T}t_{F}f.json"
            if path.exists() and not args.overwrite:
                print(f"T = {T}, F = {F}: {path} exists, skipped")
                paths.append(path)
                continue
            res = solve(T, F)
            rep = make_report(res['bracket'], "shifts",
                              dict(shifts=[list(d) for d in res['shifts']],
                                   search_score=float(res['search_score'])),
                              T, F, expected_fu=res['fu'])
            paths.append(save_report(rep, args.out_dir))
            print(f"T = {T}, F = {F}: Fu = {res['fu']}", flush=True)
    print(f"{len(paths)} reports in {args.out_dir}")
    return paths


if __name__ == "__main__":
    main()
