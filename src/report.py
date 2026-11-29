"""Bracket report: one standard format, one file pair per (T, F).

    <dir>/<T>t_<F>f.json   machine-readable (source of truth)
    <dir>/<T>t_<F>f.txt    human-readable, rendered from the json, same layout
                           as the old output_genetic_*.txt entries

JSON fields (format "iypt-bracket-report/1"):
    format, T, F, rooms, fu
    bracket          [[[team, ...] room, ...] fight, ...], teams are 1..T,
                     order in a room = first roles (reporter, opponent, reviewer, observer)
    method           "genetic" | "shifts" | "imported"
    provenance       how it was obtained; genetic: attempts, seed, best_fu, median_fu,
                     max_iter, n_kicks; shifts: shifts, search_score;
                     imported: nothing; optional: source (file it was converted from),
                     merged_from (dir it was picked from by tools/merge.py)
    fu_params        id, calibration, weights (src/params.py) the Fu was computed with
    coefficients     uncalibrated coefficients: meets, four_teams_total, first_roles,
                     room_visits, consequent_fours
    calibrated       the same multiplied by the calibration coefficients
    per_team         lists indexed by team - 1: four_team_fights, first_reporter,
                     first_opponent, first_reviewer, first_observer, consequent_fours,
                     room_visits (one list per room)
    clusters         groups of teams that never play each other (only groups of 2+)
    meets_matrix     T x T, how many times two teams met

Everything except bracket / method / provenance is derived from the bracket and
recomputed (and checked) whenever a report is loaded.
"""
import ast
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

from src import params
from src.params import CALIBRATION_COEFFICIENTS as CAL
from src.run import Bracket, FuMetric

FORMAT = "iypt-bracket-report/1"
COEF_KEYS = ("meets", "four_teams_total", "first_roles", "room_visits", "consequent_fours")


class ReportError(ValueError):
    pass


# ---------------------------------------------------------------------------
# clusters (formerly utils/check_clusters.py, same greedy algorithm)
# ---------------------------------------------------------------------------

def _never_play_together(test_team, list_of_teams, bracket):
    for second_team in list_of_teams:
        for fight in bracket:
            for room in fight:
                if second_team in room and test_team in room:
                    return False
    return True


def find_clusters(bracket, num_teams):
    """Greedy groups of teams that never play each other (groups of 2+ teams)."""
    clusters = []
    for team in range(1, num_teams + 1):
        for cluster in clusters:
            if _never_play_together(team, cluster, bracket):
                cluster.append(team)
                break
        else:
            clusters.append([team])
    return [x for x in clusters if len(x) > 1]


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------

def bracket_size(bracket):
    """(T, F) of a nested-list bracket: T = highest team number."""
    teams = [t for fight in bracket for room in fight for t in room]
    if not teams:
        raise ReportError("empty bracket")
    return max(teams), len(bracket)


def _bracket_obj(bracket, T, F):
    br = Bracket(T, F)
    br.from_list(bracket)
    return br


def make_report(bracket, method="imported", provenance=None, T=None, F=None, expected_fu=None):
    """Full report dict for a bracket; all metrics computed by FuMetric.

    If `expected_fu` is given (e.g. the Fu written in an old file) and differs
    from the recomputed one, ReportError is raised."""
    bracket = [[[int(t) for t in room] for room in fight] for fight in bracket]
    if T is None or F is None:
        T, F = bracket_size(bracket)
    try:
        fu = FuMetric(_bracket_obj(bracket, T, F))
    except Exception as exc:
        raise ReportError(f"cannot evaluate bracket for T = {T}, F = {F}: {exc!r}") from exc
    fu_value = float(fu.fu)
    if expected_fu is not None and float(expected_fu) != fu_value:
        raise ReportError(f"T = {T}, F = {F}: stated Fu {expected_fu} != recomputed Fu {fu_value}")

    coefficients = {
        "meets": float(fu.meets_coef),
        "four_teams_total": float(fu.four_team_fights_coef),
        "first_roles": int(fu.first_roles_coef),
        "room_visits": int(fu.room_visits_coef),
        "consequent_fours": int(fu.consequent_fours_coef),
    }
    fr = fu.first_roles_per_team
    return {
        "format": FORMAT,
        "T": T,
        "F": F,
        "rooms": T // 3,
        "fu": fu_value,
        "bracket": bracket,
        "method": method,
        "provenance": dict(provenance or {}),
        "fu_params": params.as_dict(),
        "coefficients": coefficients,
        "calibrated": {k: coefficients[k] * CAL[k] for k in COEF_KEYS},
        "per_team": {
            "four_team_fights": list(fu.four_team_fights_numbers),
            "first_reporter": list(fr[0]),
            "first_opponent": list(fr[1]),
            "first_reviewer": list(fr[2]),
            "first_observer": list(fr[3]),
            "consequent_fours": list(getattr(fu, "consequent_fours_per_team", [0] * T)),
            "room_visits": [list(r) for r in fu.room_visits_per_team],
        },
        "clusters": find_clusters(bracket, T),
        "meets_matrix": fu.meets_number_matrix.astype(int).tolist(),
    }


# ---------------------------------------------------------------------------
# human-readable text (same layout as the old output_genetic_*.txt entries)
# ---------------------------------------------------------------------------

def _header(rep):
    p, fu = rep["provenance"], rep["fu"]
    if rep["method"] == "genetic" and "attempts" in p:
        return (f"Fu = {fu} (best of {p['attempts']} genetic attempts, seed {p.get('seed', 'unknown')}; "
                f"best {len(p['best_fu'])} Fu: {p['best_fu']}; median Fu: {p['median_fu']})\n")
    if rep["method"] == "shifts" and "shifts" in p:
        return (f"Fu = {fu} (search score without first roles = {p['search_score']})\n"
                f"shifts = {tuple(p['shifts'])}\n")
    src = f" from {p['source']}" if p.get("source") else ""
    return f"Fu = {fu} ({rep['method']}{src})\n"


def render_txt(rep):
    T, F, bracket = rep["T"], rep["F"], rep["bracket"]
    out = io.StringIO()
    out.write(f"T = {T}, F = {F}\n")
    out.write(_header(rep))
    out.write(f"bracket = {bracket}\n\n")

    br = _bracket_obj(bracket, T, F)
    br.find_fu()
    # table-like bracket + full Fu report, without numpy's "..." summarizing
    with contextlib.redirect_stdout(out), \
            np.printoptions(threshold=sys.maxsize, linewidth=sys.maxsize):
        br.print()
        print()
        br.show_fu_results()
    out.write("\n")

    clusters = rep["clusters"]
    cl_report = [", ".join(str(t) for t in x) + f" ({len(x)} teams)" for x in clusters]
    out.write(f"Clusters: found {len(clusters)} clusters: {'; '.join(cl_report)}\n")
    out.write("=" * 80 + "\n\n")
    return out.getvalue()


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------

def natural_key(path):
    """Sort key: 7t_5f before 10t_5f."""
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", Path(path).name)]


def report_name(rep, prefix=""):
    return f"{prefix}{rep['T']}t_{rep['F']}f"


def dumps(rep):
    """Report as json text: one key per line, a fight / matrix row per line."""
    def compact(v):
        return json.dumps(v, separators=(", ", ": "))

    lines = []
    for k, v in rep.items():
        if isinstance(v, dict) and v:
            inner = ",\n".join(f"    {json.dumps(ik)}: {compact(iv)}" for ik, iv in v.items())
            lines.append(f"  {json.dumps(k)}: {{\n{inner}\n  }}")
        elif k in ("bracket", "meets_matrix") and v:
            rows = ",\n".join(f"    {compact(row)}" for row in v)
            lines.append(f"  {json.dumps(k)}: [\n{rows}\n  ]")
        else:
            lines.append(f"  {json.dumps(k)}: {compact(v)}")
    text = "{\n" + ",\n".join(lines) + "\n}\n"
    assert json.loads(text) == rep
    return text


def save_report(rep, out_dir, prefix=""):
    """Write <out_dir>/<T>t_<F>f.json and .txt; returns the json path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / report_name(rep, prefix)
    json_path, txt_path = stem.with_suffix(".json"), stem.with_suffix(".txt")
    text = render_txt(rep)  # before writing anything: fails on a broken report
    json_path.write_text(dumps(rep))
    txt_path.write_text(text)
    return json_path


def check_report(rep, path="report"):
    """Recompute a loaded report; raise ReportError if anything disagrees."""
    if rep.get("format") != FORMAT:
        raise ReportError(f"{path}: not a {FORMAT} file")
    if rep.get("fu_params", {}).get("id") != params.FU_PARAMS_ID:
        raise ReportError(f"{path}: computed with Fu parameters {rep.get('fu_params', {}).get('id')}, "
                          f"current are {params.FU_PARAMS_ID}")
    fresh = make_report(rep["bracket"], rep["method"], rep["provenance"], rep["T"], rep["F"])
    bad = [k for k in fresh if fresh[k] != rep.get(k)]
    if bad:
        raise ReportError(f"{path}: stored {', '.join(bad)} differ from the recomputed ones")
    return rep


def load_report(path, check=True):
    rep = json.loads(Path(path).read_text())
    return check_report(rep, path) if check else rep


def is_report_file(path):
    path = Path(path)
    if path.suffix != ".json":
        return False
    try:
        return json.loads(path.read_text()).get("format") == FORMAT
    except (ValueError, AttributeError):
        return False


def load_dir(directory, check=True):
    """All reports in a directory, sorted by (F, T)."""
    reps = [load_report(p, check) for p in sorted(Path(directory).glob("*.json")) if is_report_file(p)]
    return sorted(reps, key=lambda r: (r["F"], r["T"]))


# ---------------------------------------------------------------------------
# old formats
# ---------------------------------------------------------------------------

_BLOCK_RE = re.compile(r"^T = (\d+), F = (\d+)$", re.M)
_GENETIC_RE = re.compile(r"^Fu = (\S+) \(best of (\d+) genetic attempts, seed (\d+); "
                         r"best \d+ Fu: \[(.*?)\]; median Fu: (\S+)\)$", re.M)
_SHIFTS_RE = re.compile(r"^Fu = (\S+) \(search score without first roles = (\S+)\)$\n^shifts = (.*)$", re.M)
_BRACKET_RE = re.compile(r"^bracket = (.*)$", re.M)
_FU_RE = re.compile(r"^Fu = (\S+)", re.M)


def parse_legacy_txt(text, source=None):
    """Reports from an old multi-entry txt (output_genetic_*, *_yunosov_shifts,
    or a concatenation of new .txt reports). The stated Fu must match."""
    heads = list(_BLOCK_RE.finditer(text))
    reps = []
    for i, m in enumerate(heads):
        block = text[m.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        T, F = int(m.group(1)), int(m.group(2))
        bm = _BRACKET_RE.search(block)
        if not bm:
            raise ReportError(f"{source}: no 'bracket =' line for T = {T}, F = {F}")
        bracket = ast.literal_eval(bm.group(1))
        prov = {"source": str(source)} if source else {}
        if g := _GENETIC_RE.search(block):
            method, fu = "genetic", g.group(1)
            prov.update(attempts=int(g.group(2)), seed=int(g.group(3)),
                        best_fu=[float(x) for x in g.group(4).split(",") if x.strip()],
                        median_fu=float(g.group(5)))
        elif s := _SHIFTS_RE.search(block):
            method, fu = "shifts", s.group(1)
            prov.update(search_score=float(s.group(2)),
                        shifts=[list(x) for x in ast.literal_eval(s.group(3))])
        else:
            method, fu = "imported", _FU_RE.search(block).group(1)
        reps.append(make_report(bracket, method, prov, T, F, expected_fu=float(fu)))
    return reps


_MAIN_HEAD_RE = re.compile(r"^TOURNAMENT BRACKETS for (\d+) teams and (\d+) fights$", re.M)


def parse_main_txt(text, source=None):
    """The recommended bracket of an old main.py results_<T>t_<F>f.txt."""
    m = _MAIN_HEAD_RE.search(text)
    T, F = int(m.group(1)), int(m.group(2))
    attempts = int(re.search(r"^Performed (\d+) genetic optimization attempts$", text, re.M).group(1))
    all_fu = ast.literal_eval(re.search(r"^Fu for every found bracket: (.*)$", text, re.M).group(1))
    best_fu = ast.literal_eval(re.search(r"^Best \d+ Fu are: (.*)$", text, re.M).group(1))
    rec = text[text.index("Recommended bracket:"):]
    rec = rec[:rec.index("\nFu = ")]
    bracket = [[ast.literal_eval(line.split(": ", 1)[1]) for line in fight.splitlines() if line.startswith("Room ")]
               for fight in rec.split("Fight ")[1:]]
    prov = {"source": str(source)} if source else {}
    prov.update(attempts=attempts, best_fu=[float(x) for x in best_fu], median_fu=float(np.median(all_fu)))
    return [make_report(bracket, "genetic", prov, T, F, expected_fu=float(best_fu[0]))]


def load_any(path):
    """Reports from any supported file: a report .json, a bare bracket .json
    (nested list), an old multi-entry .txt or an old main.py results_*.txt."""
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict) and data.get("format") == FORMAT:
            return [check_report(data, path)]
        if isinstance(data, list):
            return [make_report(data, "imported", {"source": str(path)})]
        raise ReportError(f"{path}: unknown json content")
    text = path.read_text()
    if _MAIN_HEAD_RE.search(text):
        return parse_main_txt(text, path)
    return parse_legacy_txt(text, path)
