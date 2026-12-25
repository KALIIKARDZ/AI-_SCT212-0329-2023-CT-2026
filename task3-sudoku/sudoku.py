#!/usr/bin/env python3
"""
sudoku.py - Sudoku as a Constraint Satisfaction Problem: backtracking vs AC-3.

CSP formulation
---------------
* Variables : the 81 cells, numbered 0..80 row by row.
* Domains   : {1..9} for an empty cell, {given} for a clue.
* Constraints: all-different on every row, column and 3x3 box. As binary
  constraints: two cells that share a row, column or box (they are "peers",
  20 per cell) must hold different values.

Three solvers, ONE shared search routine, so any difference is due to AC-3 alone
-------------------------------------------------------------------------------
1. backtracking : plain chronological backtracking. Cells in fixed order (first
                  empty cell), values 1..9 in order, no propagation, no heuristics.
2. ac3          : run AC-3 once BEFORE the search to prune domains, fill in the
                  cells AC-3 fully determined, then the same backtracking.
3. mac          : AC-3 as pre-pass AND again after every assignment during search
                  (Maintaining Arc Consistency). Bonus column.

Metrics
-------
assignments : times a value was placed in a cell during search (cells fixed by the
              AC-3 pre-pass are NOT counted: they cost no search)
backtracks  : times a placed value had to be undone
AC-3 only   : arcs processed, values pruned from domains

Nothing about the puzzle is hardcoded: puzzles are read from a text file
(one puzzle per line, 81 characters, 1-9 for clues, 0 or . for blanks) or --puzzle.

Run
---
    python3 sudoku.py                          # all puzzles in puzzles.txt
    python3 sudoku.py --file my_puzzles.txt
    python3 sudoku.py --puzzle "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79"
    python3 sudoku.py --limit 200000           # give up on a solver after N assignments
    python3 sudoku.py --draw                   # also save a bar chart (needs matplotlib)
"""

import argparse
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# 1. CSP MODEL
# --------------------------------------------------------------------------- #

DIGITS = set(range(1, 10))


def _peers(cell):
    """The 20 other cells sharing a row, column or box with `cell`."""
    r, c = divmod(cell, 9)
    br, bc = 3 * (r // 3), 3 * (c // 3)
    row = {r * 9 + k for k in range(9)}
    col = {k * 9 + c for k in range(9)}
    box = {(br + a) * 9 + bc + b for a in range(3) for b in range(3)}
    return (row | col | box) - {cell}


PEERS = [_peers(i) for i in range(81)]
ARCS = [(i, j) for i in range(81) for j in sorted(PEERS[i])]   # 1620 directed arcs


class SearchLimit(Exception):
    """Raised when a solver exceeds the assignment limit."""


@dataclass
class Stats:
    assignments: int = 0
    backtracks: int = 0
    arcs: int = 0            # arcs taken off the AC-3 queue
    pruned: int = 0          # values removed from domains by AC-3
    seconds: float = 0.0
    solved: bool = False
    gave_up: bool = False
    candidates_before: int = 0
    candidates_after: int = 0
    fixed_by_ac3: int = 0    # empty cells AC-3 reduced to a single value


# --------------------------------------------------------------------------- #
# 2. AC-3 (arc consistency)
# --------------------------------------------------------------------------- #

def revise(domains, xi, xj, stats):
    """Make arc (xi, xj) consistent: delete every x in D(xi) that has no
    supporting y in D(xj) with x != y. Returns True if D(xi) changed."""
    revised = False
    for x in list(domains[xi]):
        if not any(x != y for y in domains[xj]):     # xj is forced to equal x
            domains[xi].discard(x)
            stats.pruned += 1
            revised = True
    return revised


def ac3(domains, stats, queue=None):
    """AC-3. Returns False if some domain becomes empty (no solution).

    `queue` is the starting list of arcs; default is every arc (the pre-pass).
    During search we pass only the arcs pointing at the cell just assigned.
    """
    queue = deque(ARCS if queue is None else queue)
    while queue:
        xi, xj = queue.popleft()
        stats.arcs += 1
        if revise(domains, xi, xj, stats):
            if not domains[xi]:
                return False
            for xk in PEERS[xi]:                     # xi shrank: recheck arcs into it
                if xk != xj:
                    queue.append((xk, xi))
    return True


# --------------------------------------------------------------------------- #
# 3. SEARCH (shared by all three solvers)
# --------------------------------------------------------------------------- #

def consistent(grid, cell, value):
    """True if no already-filled peer of `cell` holds `value`."""
    return all(grid[p] != value for p in PEERS[cell])


def backtrack(grid, domains, stats, maintain, limit):
    """Chronological backtracking. Cell order is fixed (first empty cell) and values
    are tried in increasing order. If `maintain`, AC-3 runs after each assignment."""
    cell = next((c for c in range(81) if grid[c] == 0), None)
    if cell is None:
        return True                                   # every cell filled: solved

    for value in sorted(domains[cell]):
        if not consistent(grid, cell, value):
            continue
        stats.assignments += 1
        if stats.assignments > limit:
            raise SearchLimit
        grid[cell] = value

        next_domains, ok = domains, True
        if maintain:                                  # MAC: propagate from this assignment
            next_domains = [set(d) for d in domains]
            next_domains[cell] = {value}
            ok = ac3(next_domains, stats, [(j, cell) for j in PEERS[cell]])

        if ok and backtrack(grid, next_domains, stats, maintain, limit):
            return True
        grid[cell] = 0                                # undo and try the next value
        stats.backtracks += 1
    return False


def solve(puzzle, method, limit):
    """Solve with 'backtracking', 'ac3' or 'mac'. Returns (grid_or_None, Stats)."""
    stats = Stats()
    grid = [int(ch) if ch in "123456789" else 0 for ch in puzzle]
    domains = [{v} if v else set(DIGITS) for v in grid]
    stats.candidates_before = sum(len(d) for d in domains)
    start = time.perf_counter()

    try:
        if method != "backtracking":
            if not ac3(domains, stats):               # contradiction: unsolvable
                stats.candidates_after = sum(len(d) for d in domains)
                return None, stats
            for i in range(81):                       # cells AC-3 fully decided
                if grid[i] == 0 and len(domains[i]) == 1:
                    grid[i] = next(iter(domains[i]))
                    stats.fixed_by_ac3 += 1
        stats.candidates_after = sum(len(d) for d in domains)
        stats.solved = backtrack(grid, domains, stats, method == "mac", limit)
    except SearchLimit:
        stats.gave_up = True
    stats.seconds = time.perf_counter() - start
    return (grid if stats.solved else None), stats


# --------------------------------------------------------------------------- #
# 4. INPUT (never hardcoded)
# --------------------------------------------------------------------------- #

def parse_puzzle(text):
    """Validate one puzzle string; return it normalised to 81 chars of 0-9."""
    text = text.strip().replace(".", "0")
    if len(text) != 81 or any(ch not in "0123456789" for ch in text):
        raise ValueError("a puzzle must be exactly 81 characters: digits 1-9, and 0 or . for blanks")
    for i, ch in enumerate(text):                     # clues must not already clash
        if ch != "0" and any(text[p] == ch for p in PEERS[i]):
            raise ValueError(f"clues conflict: two '{ch}' share a row, column or box (cell {i})")
    return text


def load_puzzles(path):
    """One puzzle per line: 81 chars, then an optional label. '#' lines and blanks ignored."""
    puzzles = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        token, _, label = line.partition(" ")
        try:
            puzzles.append((label.strip() or f"line {n}", parse_puzzle(token)))
        except ValueError as exc:
            sys.exit(f"{path}, line {n}: {exc}")
    if not puzzles:
        sys.exit(f"{path}: no puzzles found")
    return puzzles


# --------------------------------------------------------------------------- #
# 5. OUTPUT
# --------------------------------------------------------------------------- #

METHODS = (("backtracking", "1. Backtracking"),
           ("ac3",          "2. AC-3 + backtracking"),
           ("mac",          "3. AC-3 + MAC (bonus)"))


def show_grid(cells, indent="    "):
    for r in range(9):
        if r and r % 3 == 0:
            print(indent + "------+-------+------")
        parts = []
        for c in range(9):
            parts.append(str(cells[r * 9 + c]) if cells[r * 9 + c] else ".")
            if c % 3 == 2 and c != 8:
                parts.append("|")
        print(indent + " ".join(parts))


def report_puzzle(label, puzzle, limit):
    givens = [int(ch) for ch in puzzle]
    print("\n" + "=" * 80)
    print(f"PUZZLE: {label}   ({sum(1 for g in givens if g)} clues)")
    print("=" * 80)
    show_grid(givens)

    results = {}
    for key, name in METHODS:
        results[key] = solve(puzzle, key, limit)

    solutions = [g for g, _ in results.values() if g]
    assert all(s == solutions[0] for s in solutions), "solvers produced different grids!"
    if solutions:
        print("\n  Solution (identical for every solver that finished):")
        show_grid(solutions[0])

    print(f"\n  {'method':<26}{'result':>10}{'assignments':>14}{'backtracks':>12}{'time (s)':>10}")
    for key, name in METHODS:
        _, s = results[key]
        status = "gave up" if s.gave_up else "solved" if s.solved else "no solution"
        shown = f">{limit:,}" if s.gave_up else f"{s.assignments:,}"
        print(f"  {name:<26}{status:>10}{shown:>14}{s.backtracks:>12,}{s.seconds:>10.3f}")

    a = results["ac3"][1]
    print(f"\n  AC-3 pre-pass: candidate values {a.candidates_before} -> {a.candidates_after}"
          f"  ({a.pruned} pruned, {a.arcs} arcs processed)")
    print(f"  Cells AC-3 decided without any search: {a.fixed_by_ac3}"
          + ("   -> AC-3 alone solved the puzzle" if a.solved and a.assignments == 0 else ""))
    return results


def print_summary(table, limit):
    print("\n" + "=" * 80)
    print("SUMMARY - assignments made during search (fewer is better)")
    print("=" * 80)
    print(f"{'puzzle':<26}{'backtracking':>16}{'AC-3 + bt':>14}{'AC-3 + MAC':>14}")
    for label, results in table:
        cols = []
        for key, _ in METHODS:
            s = results[key][1]
            cols.append(f">{limit:,}" if s.gave_up else f"{s.assignments:,}")
        print(f"{label:<26}{cols[0]:>16}{cols[1]:>14}{cols[2]:>14}")
    print("\nReading the table:")
    print(" * Easy/medium puzzles: the AC-3 pre-pass cascades (each solved cell prunes its peers,")
    print("   which solves more cells) and finishes the puzzle with zero search.")
    print(" * Hard puzzles: no cell becomes a single value at the start, so the pre-pass only")
    print("   removes what plain backtracking already rules out by checking filled peers; the")
    print("   counts match. The big saving comes from re-running AC-3 during search (MAC).")
    print(" * Every solver that finished returned the identical grid (the program asserts this).")


def draw_chart(table, limit):
    """Grouped bar chart of assignments (symlog axis so zeros show). Never raises."""
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[--draw skipped] matplotlib not installed.  python3 -m pip install matplotlib")
        return
    try:
        fig, ax = plt.subplots(figsize=(11, 6))
        width = 0.27
        colors = ("tomato", "steelblue", "seagreen")
        for k, (key, name) in enumerate(METHODS):
            xs = [i + (k - 1) * width for i in range(len(table))]
            vals = [limit if r[key][1].gave_up else r[key][1].assignments for _, r in table]
            hatches = ["//" if r[key][1].gave_up else "" for _, r in table]
            bars = ax.bar(xs, vals, width, label=name, color=colors[k])
            for bar, h in zip(bars, hatches):
                bar.set_hatch(h)
            ax.bar_label(bars, fmt="%d", fontsize=7)
        ax.set_yscale("symlog")
        ax.set_xticks(range(len(table)))
        ax.set_xticklabels([label for label, _ in table], rotation=15, ha="right")
        ax.set_ylabel("assignments (symlog scale; hatched = gave up at limit)")
        ax.set_title("Sudoku CSP: backtracking vs AC-3")
        ax.legend()
        fig.tight_layout()
        fig.savefig("sudoku_assignments.png", dpi=150)
        print("\n[--draw] saved sudoku_assignments.png")
        if matplotlib.get_backend().lower() != "agg":
            plt.show()
    except Exception as exc:
        print(f"\n[--draw failed] {exc}")


def main():
    parser = argparse.ArgumentParser(description="Sudoku CSP: backtracking vs AC-3.")
    parser.add_argument("--file", default=str(Path(__file__).with_name("puzzles.txt")),
                        help="puzzle file, one 81-character puzzle per line (default: puzzles.txt)")
    parser.add_argument("--puzzle", help="a single 81-character puzzle instead of a file")
    parser.add_argument("--limit", type=int, default=300_000,
                        help="give up on a solver after this many assignments (default 300000)")
    parser.add_argument("--draw", action="store_true", help="save a bar chart (needs matplotlib)")
    args = parser.parse_args()

    if args.puzzle:
        try:
            puzzles = [("command line", parse_puzzle(args.puzzle))]
        except ValueError as exc:
            sys.exit(f"--puzzle: {exc}")
    elif Path(args.file).exists():
        puzzles = load_puzzles(args.file)
    else:
        sys.exit(f"puzzle file not found: {args.file}  (use --file or --puzzle)")

    table = [(label, report_puzzle(label, p, args.limit)) for label, p in puzzles]
    print_summary(table, args.limit)
    if args.draw:
        draw_chart(table, args.limit)


if __name__ == "__main__":
    main()
