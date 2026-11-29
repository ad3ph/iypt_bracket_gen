#!/usr/bin/env python3
"""Compare two sets of brackets by Fu value and bracket structure.

Each side is a report directory (<T>t_<F>f.json, see src/report.py), an old
multi-entry .txt output, or a directory of old .txt outputs. Per (T, F) it
compares the best Fu and the bracket up to renaming of team labels (and, by
default, one shared permutation of rooms in every fight: candidate room
permutations are pruned by Weisfeiler-Lehman colour refinement of teams and
rooms, each candidate is then checked exactly).

Examples:
    python tools/compare.py reports/demo_gen_opt_all_500_01.07.26 reports/final_merged_29.11.26
    python tools/compare.py 'reports/final_gen_opt_!3n_200k_28.11.26' reports/final_merged_29.11.26 --no-rename-rooms

Old .txt blocks start with a line like ``T = 7, F = 3``; the following lines
contain a ``best 5 Fu: [...]`` list and a ``bracket = [...]`` literal.
"""

import argparse
import ast
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from itertools import permutations, product
from pathlib import Path

BLOCK_RE = re.compile(r"^\s*T\s*=\s*(\d+),\s*F\s*=\s*(\d+)\s*$")
BEST5_RE = re.compile(r"best\s+5\s+Fu:\s*\[([^\]]*)\]")
BRACKET_RE = re.compile(r"^\s*bracket\s*=\s*(.*?)\s*$")


@dataclass(frozen=True)
class Block:
    """A parsed (T, F) block from an output file."""

    best_fu: Decimal | None
    bracket: list | None


def parse_blocks(path: Path) -> dict[tuple[int, int], Block]:
    """Parse (T, F) -> Block from an output file."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SystemExit(f"Error reading {path}: {exc}") from exc

    blocks: dict[tuple[int, int], Block] = {}

    for index, line in enumerate(lines):
        match = BLOCK_RE.match(line)
        if not match:
            continue

        teams = int(match.group(1))
        fights = int(match.group(2))
        key = (teams, fights)

        blocks[key] = Block(
            best_fu=_parse_best_fu(lines, index, path, teams, fights),
            bracket=_parse_bracket(lines, index, path, teams, fights),
        )

    return blocks


def _parse_best_fu(
    lines: list[str],
    index: int,
    path: Path,
    teams: int,
    fights: int,
) -> Decimal | None:
    """Extract the single best Fu value from the Fu summary line."""
    for summary_line in lines[index + 1:index + 4]:
        best5_match = BEST5_RE.search(summary_line)
        if not best5_match:
            continue

        values = [
            value.strip()
            for value in best5_match.group(1).split(",")
            if value.strip()
        ]
        if not values:
            continue

        try:
            return Decimal(values[0])
        except InvalidOperation:
            print(
                f"Warning: could not parse best Fu value in {path}, "
                f"block T = {teams}, F = {fights}: {values[0]!r}",
                file=sys.stderr,
            )
            return None

    print(
        f"Warning: no 'best 5 Fu' line found for block "
        f"T = {teams}, F = {fights} in {path}",
        file=sys.stderr,
    )
    return None


def _parse_bracket(
    lines: list[str],
    index: int,
    path: Path,
    teams: int,
    fights: int,
) -> list | None:
    """Extract the bracket literal following a block header."""
    for bracket_line in lines[index + 1:index + 5]:
        bracket_match = BRACKET_RE.match(bracket_line)
        if not bracket_match:
            continue

        try:
            return ast.literal_eval(bracket_match.group(1).strip())
        except (ValueError, SyntaxError):
            print(
                f"Warning: could not parse bracket in {path}, "
                f"block T = {teams}, F = {fights}",
                file=sys.stderr,
            )
            return None

    print(
        f"Warning: no 'bracket =' line found for block "
        f"T = {teams}, F = {fights} in {path}",
        file=sys.stderr,
    )
    return None


def load_side(path: Path) -> dict[tuple[int, int], Block]:
    """(T, F) -> Block from a report dir, an old .txt file or a dir of old .txt files."""
    if path.is_file():
        return parse_blocks(path)
    if not path.is_dir():
        raise SystemExit(f"Not found: {path}")
    blocks: dict[tuple[int, int], Block] = {}
    reports = sorted(path.glob("*.json"))
    for report in reports:
        data = json.loads(report.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("format", "").startswith("iypt-bracket-report/"):
            fu = Decimal(repr(data["fu"])) if "fu" in data else None
            blocks[(data["T"], data["F"])] = Block(fu, data["bracket"])
    if blocks:
        return blocks
    for text_file in sorted(path.glob("*.txt")):
        blocks.update(parse_blocks(text_file))
    return blocks


def brackets_equivalent(
    bracket_a: list | None,
    bracket_b: list | None,
    rename_rooms: bool = True,
) -> bool:
    """Return True if two brackets match under the requested renamings.

    With ``rename_rooms=True`` (default) team labels may be renamed and one
    shared room permutation may be applied to every fight.  With
    ``rename_rooms=False`` only team labels may be renamed.
    """
    if bracket_a is None or bracket_b is None:
        return False
    if not isinstance(bracket_a, list) or not isinstance(bracket_b, list):
        return bracket_a == bracket_b

    if rename_rooms:
        return _brackets_equivalent_with_rooms(bracket_a, bracket_b)
    return _brackets_equivalent_fixed(bracket_a, bracket_b)


def _brackets_equivalent_fixed(bracket_a: list, bracket_b: list) -> bool:
    shape_a, slots_a = _flatten_bracket(bracket_a)
    shape_b, slots_b = _flatten_bracket(bracket_b)

    if shape_a != shape_b:
        return False
    if len(set(slots_a)) != len(set(slots_b)):
        return False

    return _canonical_slot_sequence(slots_a) == _canonical_slot_sequence(slots_b)


def _brackets_equivalent_with_rooms(bracket_a: list, bracket_b: list) -> bool:
    if len(bracket_a) != len(bracket_b):
        return False
    if not bracket_a:
        return True

    room_count = len(bracket_a[0])
    if any(len(fight) != room_count for fight in bracket_a):
        return False
    if any(len(fight) != room_count for fight in bracket_b):
        return False

    team_colors_a, column_colors_a, team_colors_b, column_colors_b = (
        _refine_room_colors_pair(bracket_a, bracket_b)
    )

    if Counter(team_colors_a.values()) != Counter(team_colors_b.values()):
        return False

    groups_a: dict[int, list[int]] = {}
    for column, color in enumerate(column_colors_a):
        groups_a.setdefault(color, []).append(column)
    groups_b: dict[int, list[int]] = {}
    for column, color in enumerate(column_colors_b):
        groups_b.setdefault(color, []).append(column)

    if set(groups_a) != set(groups_b):
        return False

    choices = []
    for color, columns_a in groups_a.items():
        columns_b = groups_b[color]
        if len(columns_a) != len(columns_b):
            return False
        choices.append((columns_a, columns_b))

    for combination in product(
        *[permutations(columns_a) for columns_a, _ in choices]
    ):
        sigma = [0] * room_count
        for (columns_a, columns_b), permuted_columns_a in zip(choices, combination):
            for index, column_b in enumerate(columns_b):
                sigma[column_b] = permuted_columns_a[index]

        bracket_a_renamed_rooms = [
            [fight[sigma[column]] for column in range(room_count)]
            for fight in bracket_a
        ]

        if _brackets_equivalent_fixed(bracket_a_renamed_rooms, bracket_b):
            return True

    return False


def _flatten_bracket(
    bracket: list,
) -> tuple[tuple[tuple[int, ...], ...], tuple[object, ...]]:
    """Return the bracket shape and its slots in fixed structural order."""
    shape = tuple(
        tuple(len(room) for room in fight)
        for fight in bracket
    )
    slots = tuple(
        team
        for fight in bracket
        for room in fight
        for team in room
    )
    return shape, slots


def _canonical_slot_sequence(slots: tuple[object, ...]) -> tuple[int, ...]:
    """Canonicalize a slot sequence under arbitrary team renaming."""
    occurrences: dict[object, list[int]] = {}
    for index, team in enumerate(slots):
        occurrences.setdefault(team, []).append(index)

    ordered = sorted(
        occurrences.keys(),
        key=lambda team: tuple(occurrences[team]),
    )
    rank = {team: position for position, team in enumerate(ordered)}
    return tuple(rank[team] for team in slots)


def _refine_room_colors_pair(
    bracket_a: list,
    bracket_b: list,
) -> tuple[dict[object, int], list[int], dict[object, int], list[int]]:
    """Compute shared Weisfeiler-Lehman style colors for two brackets.

    Team and column colors are compressed with one dictionary shared by both
    brackets, so identical colors in ``bracket_a`` and ``bracket_b`` are
    directly comparable.
    """
    team_sig_a, column_sig_a, occurrences_a = _initial_room_signatures(bracket_a)
    team_sig_b, column_sig_b, occurrences_b = _initial_room_signatures(bracket_b)

    team_colors_a, team_colors_b = _compress_team_signatures(team_sig_a, team_sig_b)
    column_colors_a, column_colors_b = _compress_column_signatures(
        column_sig_a, column_sig_b
    )

    while True:
        new_column_sig_a = _column_signatures(bracket_a, team_colors_a)
        new_column_sig_b = _column_signatures(bracket_b, team_colors_b)
        new_column_a, new_column_b = _compress_column_signatures(
            new_column_sig_a, new_column_sig_b
        )

        new_team_sig_a = _team_signatures(occurrences_a, new_column_a)
        new_team_sig_b = _team_signatures(occurrences_b, new_column_b)
        new_team_a, new_team_b = _compress_team_signatures(
            new_team_sig_a, new_team_sig_b
        )

        if (
            _team_partition(team_colors_a) == _team_partition(new_team_a)
            and _team_partition(team_colors_b) == _team_partition(new_team_b)
            and _column_partition(column_colors_a) == _column_partition(new_column_a)
            and _column_partition(column_colors_b) == _column_partition(new_column_b)
        ):
            break

        team_colors_a, team_colors_b = new_team_a, new_team_b
        column_colors_a, column_colors_b = new_column_a, new_column_b

    return team_colors_a, column_colors_a, team_colors_b, column_colors_b


def _initial_room_signatures(
    bracket: list,
) -> tuple[dict[object, tuple], list[tuple], dict[object, list]]:
    """Return initial team/column signatures and team occurrences."""
    fights = bracket
    fight_count = len(fights)
    room_count = len(fights[0])

    occurrences: dict[object, list] = {}
    for fight_index, fight in enumerate(fights):
        for column_index, room in enumerate(fight):
            room_length = len(room)
            for position, team in enumerate(room):
                occurrences.setdefault(team, []).append(
                    (fight_index, column_index, position, room_length)
                )

    team_signatures = {
        label: tuple(
            sorted(
                (fight_index, room_length, position)
                for fight_index, column_index, position, room_length in occ
            )
        )
        for label, occ in occurrences.items()
    }

    column_signatures = [
        tuple(
            len(fights[fight_index][column_index])
            for fight_index in range(fight_count)
        )
        for column_index in range(room_count)
    ]

    return team_signatures, column_signatures, occurrences


def _column_signatures(bracket: list, team_colors: dict[object, int]) -> list[tuple]:
    """Refine column signatures from the current team colors."""
    room_count = len(bracket[0])
    signatures = []
    for column_index in range(room_count):
        entries = []
        for fight_index, fight in enumerate(bracket):
            room = fight[column_index]
            room_length = len(room)
            for position, team in enumerate(room):
                entries.append(
                    (team_colors[team], fight_index, position, room_length)
                )
        signatures.append(tuple(entries))
    return signatures


def _team_signatures(
    occurrences: dict[object, list],
    column_colors: list[int],
) -> dict[object, tuple]:
    """Refine team signatures from the current column colors."""
    return {
        label: tuple(
            sorted(
                (
                    column_colors[column_index],
                    fight_index,
                    position,
                    room_length,
                )
                for fight_index, column_index, position, room_length in occ
            )
        )
        for label, occ in occurrences.items()
    }


def _compress_team_signatures(
    signatures_a: dict[object, tuple],
    signatures_b: dict[object, tuple],
) -> tuple[dict[object, int], dict[object, int]]:
    """Map team signatures to shared canonical integer colors."""
    unique = sorted(set(signatures_a.values()) | set(signatures_b.values()))
    color_map = {signature: color for color, signature in enumerate(unique)}
    return (
        {label: color_map[signature] for label, signature in signatures_a.items()},
        {label: color_map[signature] for label, signature in signatures_b.items()},
    )


def _compress_column_signatures(
    signatures_a: list[tuple],
    signatures_b: list[tuple],
) -> tuple[list[int], list[int]]:
    """Map column signatures to shared canonical integer colors."""
    unique = sorted(set(signatures_a) | set(signatures_b))
    color_map = {signature: color for color, signature in enumerate(unique)}
    return (
        [color_map[signature] for signature in signatures_a],
        [color_map[signature] for signature in signatures_b],
    )


def _team_partition(team_colors: dict[object, int]) -> frozenset:
    groups: dict[int, list[object]] = {}
    for label, color in team_colors.items():
        groups.setdefault(color, []).append(label)
    return frozenset(frozenset(labels) for labels in groups.values())


def _column_partition(column_colors: list[int]) -> frozenset:
    groups: dict[int, list[int]] = {}
    for column_index, color in enumerate(column_colors):
        groups.setdefault(color, []).append(column_index)
    return frozenset(frozenset(columns) for columns in groups.values())


def _format_fu_part(first_block: Block, second_block: Block) -> str:
    if first_block.best_fu is None or second_block.best_fu is None:
        return "Fu unknown"
    if first_block.best_fu == second_block.best_fu:
        return "Fu same"
    return (
        "Fu not same "
        f"(first = {first_block.best_fu}, second = {second_block.best_fu})"
    )


def _format_bracket_part(
    first_block: Block,
    second_block: Block,
    rename_rooms: bool,
) -> str:
    if brackets_equivalent(
        first_block.bracket,
        second_block.bracket,
        rename_rooms=rename_rooms,
    ):
        return "bracket same"
    return "bracket not same"


def build_parser() -> argparse.ArgumentParser:
    """Create the command line argument parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("first", type=Path, help="report dir, old .txt file or dir of old .txt files")
    parser.add_argument("second", type=Path, help="the same for the other side")
    parser.add_argument(
        "--rename-rooms",
        dest="rename_rooms",
        action="store_true",
        help="Allow one shared room permutation in every fight (default: enabled)",
    )
    parser.add_argument(
        "--no-rename-rooms",
        dest="rename_rooms",
        action="store_false",
        help="Compare rooms only in their original order",
    )
    parser.set_defaults(rename_rooms=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    first_blocks = load_side(args.first)
    second_blocks = load_side(args.second)
    if not first_blocks or not second_blocks:
        print("Nothing to compare: no brackets found on one side.")
        return 1

    counts = Counter()
    all_keys = set(first_blocks) | set(second_blocks)
    for teams, fights in sorted(all_keys, key=lambda key: (key[1], key[0])):
        first_block = first_blocks.get((teams, fights))
        second_block = second_blocks.get((teams, fights))

        if first_block is None:
            print(f"T = {teams}, F = {fights}: not same (missing in {args.first.name})")
            counts["missing"] += 1
        elif second_block is None:
            print(f"T = {teams}, F = {fights}: not same (missing in {args.second.name})")
            counts["missing"] += 1
        else:
            fu_part = _format_fu_part(first_block, second_block)
            bracket_part = _format_bracket_part(first_block, second_block, args.rename_rooms)
            print(f"T = {teams}, F = {fights}: {fu_part}; {bracket_part}")
            counts[fu_part.split(" (")[0]] += 1
            counts[bracket_part] += 1

    print("Summary: " + ", ".join(f"{n} {what}" for what, n in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
