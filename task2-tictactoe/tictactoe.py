#!/usr/bin/env python3
"""
tictactoe.py - Minimax vs Alpha-Beta pruning on tic-tac-toe.

Both algorithms search the same game tree with the same move order and the
same scoring, so they must agree on the value of every position. Alpha-beta
simply skips branches that cannot change the result. We count every node
(every call of the search function) to prove it.

Board format: a 9-character string, row by row, 'X', 'O' or '.' for empty.
    X.O
    .X.     ->  "X.O.X...."
    ...
X always moves first, so the player to move is inferred from the piece counts.

Run
---
    python3 tictactoe.py                       # built-in positions, table of node counts
    python3 tictactoe.py --board "X.O.X...."   # your own position
    python3 tictactoe.py --draw                # also save a bar chart (needs matplotlib)
"""

import argparse
from dataclasses import dataclass

EMPTY = "."
INF = float("inf")
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8),      # rows
         (0, 3, 6), (1, 4, 7), (2, 5, 8),      # columns
         (0, 4, 8), (2, 4, 6))                 # diagonals

# (label, board) pairs used when no --board is given.
DEMO_POSITIONS = [
    ("empty board",          "........."),
    ("X took the centre",    "....X...."),
    ("X corner, O centre",   "X...O...."),
    ("O must block",         "X.O.X...."),
    ("mid-game, X to move",  "XOX.O...."),
]


# --------------------------------------------------------------------------- #
# GAME ENGINE (shared by both algorithms; no search logic here)
# --------------------------------------------------------------------------- #

def winner(board):
    """Return 'X' or 'O' if someone has three in a row, else None."""
    for a, b, c in LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def legal_moves(board):
    """Indices of empty squares, in fixed left-to-right, top-to-bottom order."""
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def play(board, move, player):
    """Return a NEW board with `player` placed on square `move`."""
    return board[:move] + player + board[move + 1:]


def other(player):
    return "O" if player == "X" else "X"


def terminal_score(board, depth):
    """Score from X's point of view if the game is over, else None.

    Depth-aware: quicker wins score higher, slower losses score higher,
    so the search prefers winning now to winning later.
    """
    w = winner(board)
    if w == "X":
        return 10 - depth
    if w == "O":
        return depth - 10
    if EMPTY not in board:
        return 0                                   # draw
    return None


def player_to_move(board):
    return "X" if board.count("X") == board.count("O") else "O"


def validate(board):
    if len(board) != 9 or any(c not in "XO." for c in board):
        raise ValueError("board must be 9 characters from X, O, '.'")
    x, o = board.count("X"), board.count("O")
    if x not in (o, o + 1):
        raise ValueError("impossible position: X must have equal or one more piece than O")
    if winner(board) or EMPTY not in board:
        raise ValueError("position is already finished; nothing to search")


def show(board, indent="    "):
    for r in range(3):
        print(indent + " ".join(board[3 * r: 3 * r + 3]))


# --------------------------------------------------------------------------- #
# SEARCH
# --------------------------------------------------------------------------- #

@dataclass
class Stats:
    nodes: int = 0          # every call of the search function
    cutoffs: int = 0        # alpha-beta only: times a branch was pruned


def minimax(board, player, depth, stats):
    """Plain minimax. X maximises, O minimises. Returns (score, best_move)."""
    stats.nodes += 1
    score = terminal_score(board, depth)
    if score is not None:
        return score, None

    best_move = None
    if player == "X":
        best = -INF
        for m in legal_moves(board):
            s, _ = minimax(play(board, m, "X"), "O", depth + 1, stats)
            if s > best:                           # strict: first best move wins ties
                best, best_move = s, m
    else:
        best = INF
        for m in legal_moves(board):
            s, _ = minimax(play(board, m, "O"), "X", depth + 1, stats)
            if s < best:
                best, best_move = s, m
    return best, best_move


def alphabeta(board, player, depth, alpha, beta, stats):
    """Minimax with alpha-beta pruning. Same result, fewer nodes.

    alpha = best score X is already guaranteed on this path (lower bound)
    beta  = best score O is already guaranteed on this path (upper bound)
    If alpha >= beta the remaining siblings cannot matter: prune them.
    """
    stats.nodes += 1
    score = terminal_score(board, depth)
    if score is not None:
        return score, None

    best_move = None
    if player == "X":
        best = -INF
        for m in legal_moves(board):
            s, _ = alphabeta(play(board, m, "X"), "O", depth + 1, alpha, beta, stats)
            if s > best:
                best, best_move = s, m
            alpha = max(alpha, best)
            if alpha >= beta:
                stats.cutoffs += 1
                break                              # prune remaining moves
    else:
        best = INF
        for m in legal_moves(board):
            s, _ = alphabeta(play(board, m, "O"), "X", depth + 1, alpha, beta, stats)
            if s < best:
                best, best_move = s, m
            beta = min(beta, best)
            if alpha >= beta:
                stats.cutoffs += 1
                break
    return best, best_move


def compare(board):
    """Run both algorithms from `board`; return a result dict."""
    player = player_to_move(board)
    mm_stats, ab_stats = Stats(), Stats()
    mm_score, mm_move = minimax(board, player, 0, mm_stats)
    ab_score, ab_move = alphabeta(board, player, 0, -INF, INF, ab_stats)
    assert (mm_score, mm_move) == (ab_score, ab_move), "alpha-beta disagrees with minimax!"
    return {
        "player": player, "move": mm_move, "score": mm_score,
        "mm_nodes": mm_stats.nodes, "ab_nodes": ab_stats.nodes,
        "cutoffs": ab_stats.cutoffs,
        "saved": 100.0 * (1 - ab_stats.nodes / mm_stats.nodes),
    }


# --------------------------------------------------------------------------- #
# OUTPUT
# --------------------------------------------------------------------------- #

def outcome_text(score):
    return "X wins" if score > 0 else "O wins" if score < 0 else "draw"


def print_report(rows):
    print("=" * 86)
    print("MINIMAX vs ALPHA-BETA  -  nodes evaluated (every search call counts as one node)")
    print("=" * 86)
    for label, board, r in rows:
        print(f"\n{label}   [{board}]   {r['player']} to move")
        show(board)
        print(f"    best move: square {r['move']}  (same for both)   "
              f"best outcome with perfect play: {outcome_text(r['score'])}")
        print(f"    minimax    : {r['mm_nodes']:>9,} nodes")
        print(f"    alpha-beta : {r['ab_nodes']:>9,} nodes   ({r['cutoffs']:,} cutoffs)")
        print(f"    saved      : {r['saved']:.1f}% fewer nodes  "
              f"({r['mm_nodes'] / r['ab_nodes']:.1f}x speed-up)")

    print("\n" + "-" * 86)
    print(f"{'position':<24}{'move':>5}{'minimax':>12}{'alpha-beta':>12}{'saved':>9}")
    for label, board, r in rows:
        print(f"{label:<24}{r['move']:>5}{r['mm_nodes']:>12,}{r['ab_nodes']:>12,}{r['saved']:>8.1f}%")
    print("\nSquares are numbered 0-8, row by row. Both algorithms picked the same move and score")
    print("in every position (the program asserts this). Alpha-beta only skips branches that")
    print("cannot change the answer.")


def draw_chart(rows):
    """Grouped bar chart of node counts (log scale). Never raises."""
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[--draw skipped] matplotlib not installed.  python3 -m pip install matplotlib")
        return
    try:
        labels = [label for label, _, _ in rows]
        mm = [r["mm_nodes"] for _, _, r in rows]
        ab = [r["ab_nodes"] for _, _, r in rows]
        xs = range(len(rows))
        width = 0.38
        fig, ax = plt.subplots(figsize=(10, 6))
        b1 = ax.bar([x - width / 2 for x in xs], mm, width, label="Minimax", color="tomato")
        b2 = ax.bar([x + width / 2 for x in xs], ab, width, label="Alpha-beta", color="seagreen")
        ax.set_yscale("log")
        ax.set_ylabel("nodes evaluated (log scale)")
        ax.set_title("Tic-tac-toe: nodes evaluated, minimax vs alpha-beta")
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.bar_label(b1, fmt="%d", fontsize=8)
        ax.bar_label(b2, fmt="%d", fontsize=8)
        ax.legend()
        fig.tight_layout()
        fig.savefig("tictactoe_nodes.png", dpi=150)
        print("\n[--draw] saved tictactoe_nodes.png")
        if matplotlib.get_backend().lower() != "agg":
            plt.show()
    except Exception as exc:
        print(f"\n[--draw failed] {exc}")


def main():
    parser = argparse.ArgumentParser(description="Minimax vs alpha-beta on tic-tac-toe.")
    parser.add_argument("--board", help='9 chars of X, O, "." e.g. "X...O...."')
    parser.add_argument("--draw", action="store_true", help="save a bar chart (needs matplotlib)")
    args = parser.parse_args()

    positions = [("your position", args.board)] if args.board else DEMO_POSITIONS
    rows = []
    for label, board in positions:
        board = board.upper()
        validate(board)
        rows.append((label, board, compare(board)))

    print_report(rows)
    if args.draw:
        draw_chart(rows)


if __name__ == "__main__":
    main()