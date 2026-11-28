"""Exhaustive search over "shift" brackets.

Teams are split into 3 groups of R = T // 3 teams.  In fight 0 team k of every
group plays in room k; in fight f >= 1 team k of group g plays in room
(k + D_g[f-1]) % R, where D_g is a permutation (of length F-1) of `allowed`.

Instead of building and scoring all len(perms)**3 brackets one by one, the Fu
metric is decomposed exactly:
  * a team's room in every fight depends only on its own group's shifts, so
    room-visit statistics depend only on that group's permutation;
  * whether two teams meet depends only on the two groups' permutations, so the
    meets excess is a sum of per-group-pair terms;
  * every room always holds exactly one team of each group (shifts are
    bijections within a group), so all rooms have 3 teams and team positions
    are fixed -> four-team, consequent-four and first-role terms are constant.
Small tables (perms x perms and perms) are computed with numpy, then an exact
branch-and-bound search finds the best combo without building the full
(perms, perms, perms) cube, so memory stays ~O(perms**2).
"""
import contextlib
import io
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import tqdm

from check_clusters import check_bracket
from check_fu import CALIBRATION_COEFFICIENTS, WEIGHTS, Bracket, FuMetric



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
    """Best shift bracket for T teams and F fights."""
    R = T // 3  # rooms == teams per group
    assert T % 3 == 0, "shift construction needs T divisible by 3"
    allowed = range(1, R)

    perms = np.array(list(permutations(allowed, F - 1)), dtype=np.int64)  # (P, F-1)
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
    print({"br": br.print(), "fu": br.fu, "shifts": (D1, D2, D3), "fu_rep": br.show_fu_results()})
    return dict(T=T, F=F, fu=br.fu, search_score=best, shifts=(D1, D2, D3), bracket=bracket_list)


if __name__ == "__main__":
    F = 5
    out_path = Path(__file__).with_name("output.txt")
    with open(out_path, "w") as out:
        for T in range(54, 58, 3):
            res = solve(T, F)
            out.write(f"T = {res['T']}, F = {res['F']}\n")
            out.write(f"Fu = {res['fu']} (search score without first roles = {res['search_score']})\n")
            out.write(f"shifts = {res['shifts']}\n")
            out.write(f"bracket = {res['bracket']}\n\n")

            # full Fu report (matrices and tables), without numpy's "..." summarizing
            br = Bracket(T, F)
            br.from_list(res['bracket'])
            br.fu = res['fu']
            report = io.StringIO()
            with contextlib.redirect_stdout(report), \
                    np.printoptions(threshold=sys.maxsize, linewidth=sys.maxsize):
                br.print()  # table-like bracket: rooms as columns, one row per fight
                print()
                br.show_fu_results()
            out.write(report.getvalue() + "\n")

            # teams that never play each other (check_clusters.py)
            clusters = check_bracket(res['bracket'], F, T)
            cl_report = [", ".join(str(t) for t in x) + f" ({len(x)} teams)" for x in clusters]
            out.write(f"Clusters: found {len(clusters)} clusters: {'; '.join(cl_report)}\n")
            out.write("=" * 80 + "\n\n")
            out.flush()
    print(f"Results saved to {out_path}")

#########")
# br_ref = Bracket(T, F)
# # br_ref.from_list(
# #     [[[1, 7, 13],  [2, 8, 14],  [3, 9, 15],  [4, 10, 16], [5, 11, 17], [6, 12, 18]],  # SF № 1
# #     [[12, 17, 4], [7, 18, 5],  [8, 13, 6],  [9, 14, 1],  [10, 15, 2], [11, 16, 3]],  # SF № 2
# #     [[15, 6, 11], [16, 1, 12], [17, 2, 7],  [18, 3, 8],  [13, 4, 9],  [14, 5, 10]],  # SF № 3
# #     [[2, 9, 18],  [3, 10, 13], [4, 11, 14], [5, 12, 15], [6, 7, 16],  [1, 8, 17]],   # SF № 4
# #     [[8, 16, 5],  [9, 17, 6],  [10, 18, 1], [11, 13, 2], [12, 14, 3], [7, 15, 4]],   # SF № 5
# #     ]
# # ) # Нашёл Илья в книжке из 2013
# # br_ref.from_list([[[1, 7, 13], [2, 8, 14], [3, 9, 15], [4, 10, 16], [5, 11, 17], [6, 12, 18]], [[17, 6, 10], [18, 1, 11], [13, 2, 12], [14, 3, 7], [15, 4, 8], [16, 5, 9]], [[7, 15, 5], [8, 16, 6], [9, 17, 1], [10, 18, 2], [11, 13, 3], [12, 14, 4]], [[4, 10, 13], [5, 11, 14], [6, 12, 15], [1, 7, 16], [2, 8, 17], [3, 9, 18]], [[17, 3, 7], [18, 4, 8], [13, 5, 9], [14, 6, 10], [15, 1, 11], [16, 2, 12]]]) # Сгенерил Артем случайными сдвигами
# br_ref.from_list([
#     [[4, 18, 13], [8, 6, 14],  [2, 5, 9],   [16, 10, 12], [17, 7, 11], [1, 15, 3]],
#     [[7, 8, 2],   [13, 12, 1], [5, 18, 17], [14, 15, 4],  [9, 16, 6],  [11, 3, 10]],
#     [[1, 10, 17], [3, 2, 18],  [13, 16, 8], [11, 14, 5],  [9, 15, 7],  [6, 4, 12]],
#     [[15, 12, 5], [2, 1, 14],  [10, 7, 6],  [8, 9, 18],   [17, 13, 3], [16, 11, 4]],
#     [[14, 17, 16], [4, 3, 9],  [12, 2, 11], [15, 6, 13],  [10, 5, 8],  [18, 1, 7]],
# ])
# br_ref.find_fu()
# br_ref.print()
# print({"br_ref": br_ref.print(), "fu": br_ref.fu, "fu_rep": br_ref.show_fu_results()})