"""Fast hill-climbing optimizer (same algorithm as run.get_optimized_bracket).

One attempt:
  1. start from a random bracket (teams shuffled in every fight, the first
     T % 3 rooms hold 4 teams - same as the original pure-Python generator);
  2. pick a swap of two random teams inside one random fight;
  3. keep the swap if Fu decreases, otherwise drop it;
     after every improvement optionally do `n_kicks` random swaps
     ("sleep-like rearrangement") to escape local minima;
  4. stop after `max_iter` swaps in a row without improvement;
  5. return the best bracket seen.

Speedups compared to the pure-Python loop:
  * Fu is kept as running counts. The Fu after a candidate swap of teams x, y
    is computed WITHOUT changing the state (only x, y and their room mates are
    looked at), and the state is updated only when the swap is accepted.
    The value uses exactly the same formula and rounding as FuMetric.
  * no copies of the bracket, no allocations in the loop;
  * the loop is compiled with numba, and many attempts run in parallel threads
    in a single call (`optimize_batch`), each with its own seed.
"""
import numpy as np
from numba import njit, prange

# ---------------------------------------------------------------------------
# state layout
#   br[f, i]          team (0-based) at flat position i of fight f
#   room_of[f, i]     room index of position i in fight f
#   pos_of[f, i]      position inside that room (first role index)
#   room_start[f, r]  first flat position of room r in fight f
#   room_size[f, r]   number of teams in room r of fight f
#   meets[t, u]       how many times teams t and u met (symmetric, diagonal 0)
#   rv[t, r]          visits of team t to room r
#   fr[t, k]          how many times team t had first role k (k = 0..3)
#   fc[t]             number of four-team fights of team t
#   four[f, t]        1 if team t is in a four-team room in fight f
#   cons[t]           consequent four-team fights of team t
#   acc               int64 accumulators:
#       0: meets excess over ordered pairs (sum of max(0, meets - 1))
#       1: sum over teams of (max - min) first roles
#       2: sum over teams of (max - min) room visits
#       3: sum of cons
#   rvd[t], frd[t]    per-team (max - min) of rv and fr
#   fcoef[0]          current four-team coefficient
# ---------------------------------------------------------------------------


@njit(cache=True)
def _spread_mod(row, dec, inc):
    """max - min of `row` with row[dec] - 1 and row[inc] + 1 (no copy)."""
    lo = np.int64(1 << 30)
    hi = np.int64(-(1 << 30))
    for r in range(row.shape[0]):
        v = row[r]
        if r == dec:
            v -= 1
        if r == inc:
            v += 1
        if v < lo:
            lo = v
        if v > hi:
            hi = v
    return hi - lo


@njit(cache=True)
def _four_coef_mod(fc, x, fx, y, fy):
    """round(std(fc) / mean(fc), 3) (0 if mean == 0) with fc[x] = fx and
    fc[y] = fy, computed in place without allocating."""
    n = fc.shape[0]
    s = 0.0
    for t in range(n):
        s += fx if t == x else (fy if t == y else fc[t])
    mean = s / n
    if mean == 0:
        return 0.0
    ss = 0.0
    for t in range(n):
        d = (fx if t == x else (fy if t == y else fc[t])) - mean
        ss += d * d
    return np.round(np.sqrt(ss / n) / mean, 3)


@njit(cache=True)
def _cons_mod(four, t, f, flag, F):
    """consequent four-team fights of team t with four[f, t] = flag."""
    c = 0
    for g in range(F - 1):
        a = flag if g == f else four[g, t]
        b = flag if g + 1 == f else four[g + 1, t]
        if a == 1 and b == 1:
            c += 1
    return c


@njit(cache=True)
def _fu(meets_excess, four_coef, fr_sum, rv_sum, cons_sum, cw):
    """Same expression as FuMetric._find_fu; cw = [C_m, W_m, C_4, W_4, C_fr,
    W_fr, C_rv, W_rv, C_c4, W_c4] (calibration, weight pairs)."""
    meets_coef = float(meets_excess)
    return np.round(meets_coef * cw[0] * cw[1]
                    + four_coef * cw[2] * cw[3]
                    + fr_sum * cw[4] * cw[5]
                    + rv_sum * cw[6] * cw[7]
                    + cons_sum * cw[8] * cw[9], 3)


@njit(cache=True)
def init_state(br, room_of, pos_of, room_size, T, F, R):
    meets = np.zeros((T, T), dtype=np.int32)
    rv = np.zeros((T, R), dtype=np.int32)
    fr = np.zeros((T, 4), dtype=np.int32)
    fc = np.zeros(T, dtype=np.int32)
    four = np.zeros((F, T), dtype=np.int8)
    for f in range(F):
        for i in range(T):
            t = br[f, i]
            r = room_of[f, i]
            rv[t, r] += 1
            fr[t, pos_of[f, i]] += 1
            if room_size[f, r] == 4:
                fc[t] += 1
                four[f, t] = 1
            for j in range(T):
                if j != i and room_of[f, j] == r:
                    meets[t, br[f, j]] += 1
    cons = np.zeros(T, dtype=np.int32)
    rvd = np.zeros(T, dtype=np.int32)
    frd = np.zeros(T, dtype=np.int32)
    acc = np.zeros(4, dtype=np.int64)
    for t in range(T):
        cons[t] = _cons_mod(four, t, -1, 0, F) if F >= 2 else 0
        rvd[t] = _spread_mod(rv[t], -1, -1)
        frd[t] = _spread_mod(fr[t], -1, -1)
        acc[1] += frd[t]
        acc[2] += rvd[t]
        acc[3] += cons[t]
        for u in range(T):
            if meets[t, u] > 1:
                acc[0] += meets[t, u] - 1
    fcoef = np.zeros(1)
    fcoef[0] = _four_coef_mod(fc, -1, 0, -1, 0)
    return meets, rv, fr, fc, four, cons, rvd, frd, acc, fcoef


@njit(cache=True)
def fu_value(acc, fcoef, cw):
    return _fu(acc[0], fcoef[0], acc[1], acc[2], acc[3], cw)


@njit(cache=True)
def swap_fu(f, i, j, br, room_of, pos_of, room_start, room_size, F,
            meets, rv, fr, fc, four, cons, rvd, frd, acc, fcoef, cw):
    """Fu after swapping positions i and j of fight f. Does not change anything."""
    x = br[f, i]
    y = br[f, j]
    A = room_of[f, i]
    B = room_of[f, j]
    pi = pos_of[f, i]
    pj = pos_of[f, j]

    d_meets = 0
    d_rv = 0
    d_cons = 0
    four_coef = fcoef[0]
    if A != B:
        # x leaves room A for B, y leaves B for A; all touched meets entries
        # are distinct, so their changes are independent
        for k in range(room_start[f, A], room_start[f, A] + room_size[f, A]):
            if k != i:
                z = br[f, k]
                if meets[x, z] >= 2:
                    d_meets -= 2
                if meets[y, z] >= 1:
                    d_meets += 2
        for k in range(room_start[f, B], room_start[f, B] + room_size[f, B]):
            if k != j:
                z = br[f, k]
                if meets[y, z] >= 2:
                    d_meets -= 2
                if meets[x, z] >= 1:
                    d_meets += 2
        d_rv = (_spread_mod(rv[x], A, B) - rvd[x]) + (_spread_mod(rv[y], B, A) - rvd[y])

        sA4 = 1 if room_size[f, A] == 4 else 0
        sB4 = 1 if room_size[f, B] == 4 else 0
        if sA4 != sB4:
            four_coef = _four_coef_mod(fc, x, fc[x] + sB4 - sA4, y, fc[y] + sA4 - sB4)
            if F >= 2:
                d_cons = (_cons_mod(four, x, f, sB4, F) - cons[x]) \
                    + (_cons_mod(four, y, f, sA4, F) - cons[y])

    d_fr = 0
    if pi != pj:
        d_fr = (_spread_mod(fr[x], pi, pj) - frd[x]) + (_spread_mod(fr[y], pj, pi) - frd[y])

    return _fu(acc[0] + d_meets, four_coef, acc[1] + d_fr, acc[2] + d_rv, acc[3] + d_cons, cw)


@njit(cache=True)
def apply_swap(f, i, j, br, room_of, pos_of, room_start, room_size, F,
               meets, rv, fr, fc, four, cons, rvd, frd, acc, fcoef):
    """Swap positions i and j of fight f, updating all statistics."""
    x = br[f, i]
    y = br[f, j]
    A = room_of[f, i]
    B = room_of[f, j]
    pi = pos_of[f, i]
    pj = pos_of[f, j]

    if A != B:
        for k in range(room_start[f, A], room_start[f, A] + room_size[f, A]):
            if k != i:
                z = br[f, k]
                if meets[x, z] >= 2:
                    acc[0] -= 2
                meets[x, z] -= 1
                meets[z, x] -= 1
                if meets[y, z] >= 1:
                    acc[0] += 2
                meets[y, z] += 1
                meets[z, y] += 1
        for k in range(room_start[f, B], room_start[f, B] + room_size[f, B]):
            if k != j:
                z = br[f, k]
                if meets[y, z] >= 2:
                    acc[0] -= 2
                meets[y, z] -= 1
                meets[z, y] -= 1
                if meets[x, z] >= 1:
                    acc[0] += 2
                meets[x, z] += 1
                meets[z, x] += 1

        rv[x, A] -= 1
        rv[x, B] += 1
        rv[y, B] -= 1
        rv[y, A] += 1
        for t in (x, y):
            d = _spread_mod(rv[t], -1, -1)
            acc[2] += d - rvd[t]
            rvd[t] = d

        sA4 = 1 if room_size[f, A] == 4 else 0
        sB4 = 1 if room_size[f, B] == 4 else 0
        if sA4 != sB4:
            fc[x] += sB4 - sA4
            fc[y] += sA4 - sB4
            four[f, x] = sB4
            four[f, y] = sA4
            if F >= 2:
                for t in (x, y):
                    c = _cons_mod(four, t, -1, 0, F)
                    acc[3] += c - cons[t]
                    cons[t] = c
            fcoef[0] = _four_coef_mod(fc, -1, 0, -1, 0)

    if pi != pj:
        fr[x, pi] -= 1
        fr[x, pj] += 1
        fr[y, pj] -= 1
        fr[y, pi] += 1
        for t in (x, y):
            d = _spread_mod(fr[t], -1, -1)
            acc[1] += d - frd[t]
            frd[t] = d

    br[f, i] = y
    br[f, j] = x


@njit(cache=True)
def _random_pair(T):
    i = np.random.randint(0, T)
    j = np.random.randint(0, T - 1)
    if j >= i:
        j += 1  # any two distinct positions of the fight
    return i, j


@njit(cache=True)
def optimize(br, room_of, pos_of, room_start, room_size, T, F, R, max_iter, n_kicks, cw):
    """One optimization attempt from bracket `br` (modified in place), using
    the current thread's numpy random state. Returns (best bracket, best Fu).
    n_kicks = 0 disables sleep rearrangement."""
    meets, rv, fr, fc, four, cons, rvd, frd, acc, fcoef = init_state(
        br, room_of, pos_of, room_size, T, F, R)
    cur = fu_value(acc, fcoef, cw)
    best = cur
    best_br = br.copy()

    it = 0
    while True:
        it += 1
        f = np.random.randint(0, F)
        i, j = _random_pair(T)
        new = swap_fu(f, i, j, br, room_of, pos_of, room_start, room_size, F,
                      meets, rv, fr, fc, four, cons, rvd, frd, acc, fcoef, cw)
        if new < cur:
            apply_swap(f, i, j, br, room_of, pos_of, room_start, room_size, F,
                       meets, rv, fr, fc, four, cons, rvd, frd, acc, fcoef)
            cur = new
            if cur < best:
                best = cur
                best_br[:, :] = br
            # sleep-like rearrangement: random swaps, accepted unconditionally
            if n_kicks > 0:
                for _ in range(n_kicks):
                    f = np.random.randint(0, F)
                    i, j = _random_pair(T)
                    apply_swap(f, i, j, br, room_of, pos_of, room_start, room_size, F,
                               meets, rv, fr, fc, four, cons, rvd, frd, acc, fcoef)
                cur = fu_value(acc, fcoef, cw)
            it = 0
        if it > max_iter:
            break
    return best_br, best


@njit(cache=True, parallel=True)
def optimize_batch(seeds, room_of, pos_of, room_start, room_size, T, F, R, max_iter, n_kicks, cw):
    """Independent attempts in parallel threads, attempt k seeded with seeds[k]
    (results don't depend on the number of threads).
    Returns (best Fu per attempt, best bracket per attempt as int16 (n, F, T))."""
    n = seeds.shape[0]
    out_fu = np.empty(n)
    out_br = np.empty((n, F, T), dtype=np.int16)
    for k in prange(n):
        np.random.seed(seeds[k])
        br = np.empty((F, T), dtype=np.int64)
        for f in range(F):
            br[f] = np.random.permutation(T)
        best_br, best = optimize(br, room_of, pos_of, room_start, room_size,
                                 T, F, R, max_iter, n_kicks, cw)
        out_fu[k] = best
        for f in range(F):
            for i in range(T):
                out_br[k, f, i] = best_br[f, i]
    return out_fu, out_br


# ---------------------------------------------------------------------------
# python helpers
# ---------------------------------------------------------------------------

def layout(T, F):
    """Room layout of the random generator: T // 3 rooms, the first T % 3 of
    them with 4 teams. Returns (room_of, pos_of, room_start, room_size)."""
    R = T // 3
    sizes = [4 if r < T % 3 else 3 for r in range(R)]
    room_of = np.zeros((F, T), dtype=np.int64)
    pos_of = np.zeros((F, T), dtype=np.int64)
    room_start = np.zeros((F, R), dtype=np.int64)
    room_size = np.zeros((F, R), dtype=np.int64)
    for f in range(F):
        i = 0
        for r, s in enumerate(sizes):
            room_start[f, r] = i
            room_size[f, r] = s
            for p in range(s):
                room_of[f, i] = r
                pos_of[f, i] = p
                i += 1
    return room_of, pos_of, room_start, room_size


def to_arrays(bracket_list, T):
    """Nested list bracket -> (br, room_of, pos_of, room_start, room_size)."""
    F = len(bracket_list)
    R = max(len(fight) for fight in bracket_list)
    br = np.zeros((F, T), dtype=np.int64)
    room_of = np.zeros((F, T), dtype=np.int64)
    pos_of = np.zeros((F, T), dtype=np.int64)
    room_start = np.zeros((F, R), dtype=np.int64)
    room_size = np.zeros((F, R), dtype=np.int64)
    for f, fight in enumerate(bracket_list):
        i = 0
        for r, room in enumerate(fight):
            room_start[f, r] = i
            room_size[f, r] = len(room)
            for p, team in enumerate(room):
                br[f, i] = team - 1
                room_of[f, i] = r
                pos_of[f, i] = p
                i += 1
        assert i == T, "every team must play exactly once in every fight"
    return br, room_of, pos_of, room_start, room_size


def to_list(br, room_start, room_size):
    """Optimizer array -> nested list bracket (teams 1-based)."""
    return [[[int(br[f, k]) + 1 for k in range(room_start[f, r], room_start[f, r] + room_size[f, r])]
             for r in range(room_size.shape[1]) if room_size[f, r] > 0]
            for f in range(br.shape[0])]


def weights_vector(calibration, weights):
    keys = ['meets', 'four_teams_total', 'first_roles', 'room_visits', 'consequent_fours']
    return np.array([v for k in keys for v in (calibration[k], weights[k])], dtype=np.float64)


def run_batch(T, F, seeds, max_iter, n_kicks, calibration, weights):
    """Run len(seeds) attempts in parallel. Returns (Fu per attempt, best
    brackets as int16 array (n, F, T), room_start, room_size); convert a
    bracket with to_list(brs[k], room_start, room_size)."""
    room_of, pos_of, room_start, room_size = layout(T, F)
    seeds = np.asarray(seeds, dtype=np.int64)
    fus, brs = optimize_batch(seeds, room_of, pos_of, room_start, room_size, T, F, T // 3,
                              max_iter, n_kicks, weights_vector(calibration, weights))
    return fus, brs, room_start, room_size
