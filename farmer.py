#!/usr/bin/env python3
"""
farmer.py - Farmer / Leopard / Goat / Grass river crossing, solved with BFS and DFS.

Rules
-----
* The farmer rows a boat that carries himself plus AT MOST ONE item.
* When the farmer is NOT with them: the leopard eats the goat, the goat eats the grass.

State
-----
(farmer, leopard, goat, grass), each 0 = left bank, 1 = right bank.
START = (0,0,0,0)    GOAL = (1,1,1,1)

Run
---
    python3 farmer.py            # core demo, standard library only
    python3 farmer.py --draw     # also draw the graph (needs networkx + matplotlib)

Layout of this file
-------------------
1. Puzzle model : is_valid, get_neighbors, build_graph   (no search logic here)
2. Search       : bfs, dfs                               (no puzzle rules here)
3. Printing     : adjacency list, search tree, solution trace
4. Optional drawing and main()
"""

import argparse
from collections import deque
from dataclasses import dataclass, field
from itertools import product
from typing import NamedTuple, Optional

# --------------------------------------------------------------------------- #
# 1. PUZZLE MODEL
# --------------------------------------------------------------------------- #

FARMER, LEOPARD, GOAT, GRASS = range(4)        # indices into the state tuple
NAMES = ("Farmer", "Leopard", "Goat", "Grass")
BANK = {0: "left", 1: "right"}

START = (0, 0, 0, 0)
GOAL = (1, 1, 1, 1)


class Move(NamedTuple):
    """One legal transition out of a state."""
    state: tuple              # the state we arrive in
    cargo: Optional[int]      # index of the item carried, or None if alone
    label: str                # human-readable description


def is_valid(state):
    """True if nothing gets eaten in this state."""
    f, l, g, r = state
    if l == g != f:
        return False
    if g == r != f:
        return False
    return True


def get_neighbors(state):
    """All legal moves from `state`, as a list of Move objects."""
    farmer_bank = state[FARMER]
    far_bank = 1 - farmer_bank
    moves = []
    for cargo in (None, LEOPARD, GOAT, GRASS):
        if cargo is not None and state[cargo] != farmer_bank:
            continue
        nxt = list(state)
        nxt[FARMER] = far_bank
        if cargo is not None:
            nxt[cargo] = far_bank
        nxt = tuple(nxt)
        if not is_valid(nxt):
            continue
        what = "crosses alone" if cargo is None else f"takes {NAMES[cargo]}"
        moves.append(Move(nxt, cargo, f"Farmer {what} → {BANK[far_bank]}"))
    return moves


def build_graph():
    """Adjacency list {state: [Move, ...]} over every valid state (10 of 16)."""
    return {s: get_neighbors(s) for s in product((0, 1), repeat=4) if is_valid(s)}


# --------------------------------------------------------------------------- #
# 2. SEARCH
# --------------------------------------------------------------------------- #

@dataclass
class SearchResult:
    name: str
    path: list = field(default_factory=list)
    moves: list = field(default_factory=list)
    order: list = field(default_factory=list)
    tree: dict = field(default_factory=dict)

    @property
    def found(self):
        return bool(self.path)


def _reconstruct(parent, goal):
    if goal not in parent:
        return [], []
    path, moves = [goal], []
    while parent[path[-1]] is not None:
        prev, label = parent[path[-1]]
        path.append(prev)
        moves.append(label)
    return path[::-1], moves[::-1]


def bfs(start, goal):
    """Breadth-first search: FIFO queue. Shortest path guaranteed."""
    result = SearchResult("BFS")
    parent = {start: None}
    frontier = deque([start])
    while frontier:
        state = frontier.popleft()
        result.order.append(state)
        if state == goal:
            break
        for move in get_neighbors(state):
            is_new = move.state not in parent
            result.tree.setdefault(state, []).append((move.state, move.label, is_new))
            if is_new:
                parent[move.state] = (state, move.label)
                frontier.append(move.state)
    result.path, result.moves = _reconstruct(parent, goal)
    return result


def dfs(start, goal):
    """Depth-first search (recursive). Finds A path; no optimality guarantee."""
    result = SearchResult("DFS")
    parent = {start: None}

    def visit(state):
        result.order.append(state)
        if state == goal:
            return True
        for move in get_neighbors(state):
            is_new = move.state not in parent
            result.tree.setdefault(state, []).append((move.state, move.label, is_new))
            if is_new:
                parent[move.state] = (state, move.label)
                if visit(move.state):
                    return True
        return False

    visit(start)
    result.path, result.moves = _reconstruct(parent, goal)
    return result


def verify_path(path):
    """Sanity check: every step is a legal move and the path ends at GOAL."""
    if not path:
        return False
    ok_steps = all(any(m.state == b for m in get_neighbors(a))
                   for a, b in zip(path, path[1:]))
    return ok_steps and path[0] == START and path[-1] == GOAL


# --------------------------------------------------------------------------- #
# 3. PRINTING
# --------------------------------------------------------------------------- #

def fmt(state):
    return "(" + ",".join(map(str, state)) + ")"


def describe(state):
    left = " ".join(n for n, s in zip(NAMES, state) if s == 0) or "-"
    right = " ".join(n for n, s in zip(NAMES, state) if s == 1) or "-"
    return f"{left:<25} ~~river~~  {right}"


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_adjacency(graph):
    banner("1. STATE GRAPH (adjacency list) - every valid state and its legal moves")
    print(f"{len(graph)} valid states out of 16. State = (farmer,leopard,goat,grass), 0=left 1=right.\n")
    for state in sorted(graph):
        tag = "  [START]" if state == START else "  [GOAL]" if state == GOAL else ""
        print(f"{fmt(state)}{tag}")
        for m in graph[state]:
            print(f"      {m.label:<32} -> {fmt(m.state)}")


def print_tree(result):
    on_path = set(result.path)
    print(f"\n{result.name} search tree  (* = on solution path; 'seen' = pruned by visited set)")

    def walk(state, prefix):
        kids = result.tree.get(state, [])
        for i, (child, label, is_new) in enumerate(kids):
            last = i == len(kids) - 1
            branch = "└─ " if last else "├─ "
            if is_new:
                mark = " *" if child in on_path else ""
                goal = "  <-- GOAL" if child == GOAL else ""
                print(f"{prefix}{branch}{label}  →  {fmt(child)}{mark}{goal}")
                walk(child, prefix + ("   " if last else "│  "))
            else:
                print(f"{prefix}{branch}{label}  →  {fmt(child)}  (seen)")

    print(f"{fmt(START)} *")
    walk(START, "")
    order = "  ".join(f"{i}:{fmt(s)}" for i, s in enumerate(result.order, 1))
    print(f"\nVisit order ({len(result.order)} states): {order}")


def print_solution(result):
    print(f"\n{result.name} solution path ({len(result.moves)} crossings):")
    print(f"  start   {fmt(START)}  {describe(START)}")
    for i, (label, state) in enumerate(zip(result.moves, result.path[1:]), 1):
        print(f"  {i:>2}. {label:<30} {fmt(state)}  {describe(state)}")


# --------------------------------------------------------------------------- #
# 4. OPTIONAL DRAWING + MAIN
# --------------------------------------------------------------------------- #

def draw_graph(graph, path):
    """Draw the state graph with the solution path in red. Never raises."""
    try:
        import networkx as nx
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[--draw skipped] networkx and/or matplotlib not installed.\n"
              "  Install with: python3 -m pip install networkx matplotlib")
        return
    try:
        G = nx.DiGraph()
        edge_labels = {}
        for state, moves in graph.items():
            for m in moves:
                G.add_edge(state, m.state)
                edge_labels[(state, m.state)] = (
                    "alone" if m.cargo is None else NAMES[m.cargo]
                )
        path_edges = set(zip(path, path[1:]))
        path_edges |= {(b, a) for (a, b) in path_edges}
        edge_colors = ["red" if e in path_edges else "lightgray" for e in G.edges()]
        edge_widths = [3 if e in path_edges else 1 for e in G.edges()]
        node_colors = ["limegreen" if n == START else "gold" if n == GOAL
                       else "lightsalmon" if n in path else "lightgray" for n in G.nodes()]
        pos = nx.spring_layout(G, seed=3)
        plt.figure(figsize=(11, 8))
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1500)
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths,
                               arrows=True, arrowstyle="-|>", arrowsize=14,
                               connectionstyle="arc3,rad=0.08")
        nx.draw_networkx_labels(G, pos, labels={n: fmt(n) for n in G.nodes()}, font_size=8)
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7)
        plt.title("Farmer / Leopard / Goat / Grass - state graph (solution path in red)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("farmer_graph.png", dpi=150)
        print("\n[--draw] saved farmer_graph.png")
        try:
            plt.show()
        except Exception:
            pass
    except Exception as exc:
        print(f"\n[--draw failed] {exc}")


def main():
    parser = argparse.ArgumentParser(description="Farmer/leopard/goat/grass puzzle: BFS vs DFS.")
    parser.add_argument("--draw", action="store_true",
                        help="draw the state graph (requires networkx + matplotlib)")
    args = parser.parse_args()

    graph = build_graph()
    print_adjacency(graph)

    banner("2. SEARCH TREES - what each algorithm actually explored")
    results = [bfs(START, GOAL), dfs(START, GOAL)]
    for r in results:
        print_tree(r)

    banner("3. SOLUTION PATHS")
    for r in results:
        assert r.found and verify_path(r.path), f"{r.name} returned an invalid path"
        print_solution(r)

    banner("4. COMPARISON")
    print(f"{'':<6}{'crossings':>10}{'states visited':>16}")
    for r in results:
        print(f"{r.name:<6}{len(r.moves):>10}{len(r.order):>16}")
    bfs_r, dfs_r = results
    print("\nBFS is guaranteed to return the shortest path; DFS is not.")
    if len(dfs_r.moves) == len(bfs_r.moves):
        print("Here both found 7 crossings: this state graph is one cycle with equal-length\n"
              "arms, so every simple path is optimal. Compare the search trees instead.")

    if args.draw:
        draw_graph(graph, bfs_r.path)


if __name__ == "__main__":
    main()
