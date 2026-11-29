# Bracket Matching Under Team and Room Renaming

## Goal

Extend [`compare_outputs.py`](../compare_outputs.py) so that bracket comparison
supports an optional `rename_rooms` flag.

- `rename_rooms=False` (current behavior): only team labels may be renamed.
  Fight order, room order, and team order inside each room stay fixed.
- `rename_rooms=True`: team labels may be renamed, and room positions may also
  be renamed globally. A room renaming applies the same room permutation to
  every fight. Fights always stay fixed, and team order inside each room stays
  fixed.

## Representation

A bracket is:

```
bracket = [          # fights, fixed order
  [                  # rooms within the fight
    [1, 5, 4, 2],    # teams inside the room, fixed order
    [6, 3, 7],
  ],
  ...
]
```

With `rename_rooms=True`, the room index inside every fight may be permuted by
one shared permutation. Visually this means room columns of the whole bracket
can be swapped together, but fights cannot move.

## Algorithm for `rename_rooms=False`

Flatten the bracket into a fixed sequence of slots. Each team label is
identified by the ordered tuple of slot indices it occupies. Sorting teams by
this tuple gives a unique canonical relabeling, and two brackets are equivalent
exactly when their canonical slot sequences are equal.

This is the existing fast exact algorithm.

## Algorithm for `rename_rooms=True`

The bracket is treated as `F` fights by `R` room columns. Each cell is a room
(an ordered tuple of team labels). We need to decide whether there exists:

- a global room-column permutation `sigma`, and
- a global team-label permutation `pi`,

such that applying both transforms one bracket into the other.

The key idea is to search for `sigma`. Once a candidate `sigma` is fixed, the
problem reduces to the exact fixed-column team-equivalence check used by the
`rename_rooms=False` path.

### Step 1: shape compatibility

Require the same number of fights `F` and the same number of room columns `R`.
For each column, compute its length vector over fights:

```
length_vector[j] = (len(room[0][j]), len(room[1][j]), ..., len(room[F-1][j]))
```

A column of bracket A can only map to a column of bracket B with the same
length vector.

### Step 2: Weisfeiler-Lehman style color refinement

This step computes renaming-invariant colors for teams and columns so that the
column search is heavily pruned.

Initial colors:

- `team_color[label]` = sorted tuple over its fights of
  `(fight, room_length, position_in_room)`. This ignores column identity and is
  therefore invariant under room renaming.
- `column_color[j]` = `length_vector[j]`.

Refinement, repeated until stable:

1. New `column_color[j]` = ordered tuple over fights and positions of
   `(team_color[team], fight, position, room_length)`.
2. New `team_color[label]` = sorted tuple over its occurrences of
   `(column_color[column], fight, position, room_length)`.
3. Map unique signatures to fresh canonical colors.

The final `column_color` classes are the groups within which columns may still
be permuted. For generated bracket data these groups are expected to be very
small, usually singletons.

### Step 3: column permutation search

Enumerate only the column bijections that preserve the final column color
classes. For each candidate `sigma`:

1. Reorder the columns of bracket A by `sigma`.
2. Test whether the reordered bracket A is equivalent to bracket B under team
   renaming alone, using the fast fixed-column canonicalization from the
   `rename_rooms=False` path.

If any candidate passes, the brackets are equivalent under `rename_rooms=True`.

### Correctness

The search is exhaustive over all column permutations consistent with the
renaming-invariant column colors. The per-candidate leaf test is exact.
Color refinement is invariant under both team and room renaming, so it never
prunes a valid mapping.

## API and CLI changes

- [`brackets_equivalent()`](../compare_outputs.py) gains a parameter whose
  default is on:

```python
def brackets_equivalent(bracket_a, bracket_b, rename_rooms: bool = True) -> bool:
    ...
```

- [`compare_outputs.py`](../compare_outputs.py) gains CLI flags. Room renaming
  is enabled by default and can be turned off explicitly:

```text
--rename-rooms      allow the same global room permutation in every fight (default)
--no-rename-rooms   compare rooms only in their original order
```

- The report keeps its current row shape; the bracket verdict reflects the
  chosen mode:

```text
T = 7, F = 3: Fu same; bracket not same
```

## Validation plan

1. Unit-check `rename_rooms=False` remains unchanged.
2. Unit-check the new example set with `rename_rooms=True`:
   - `bracket_1` vs `bracket_1_renamed` -> True
   - `bracket_1` vs `bracket_2` -> True
   - `bracket_1` vs `bracket_3` -> False
3. Run the tool on `local` vs `serge` without `--rename-rooms` (previous
   behavior) and with `--rename-rooms`.
