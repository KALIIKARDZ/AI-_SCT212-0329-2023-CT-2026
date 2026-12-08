# Farmer / Leopard / Goat / Grass — BFS vs DFS

A runnable demo for an AI class assignment on **uninformed search**.

## The puzzle

A farmer must move a leopard, a goat, and some grass across a river using a
boat that carries the farmer plus **at most one** item. When the farmer is
absent, the leopard eats the goat and the goat eats the grass.

State = `(farmer, leopard, goat, grass)`, `0` = left bank, `1` = right bank.
Start `(0,0,0,0)`, goal `(1,1,1,1)`.

## Run

```bash
python3 farmer.py           # core demo — standard library only
python3 farmer.py --draw    # also draw the graph (needs networkx + matplotlib)
