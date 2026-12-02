# Nonogram solver

An original nonogram solver written for make.fun's
["Build the best nonogram solver, 2 December 2026" bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202).

## Approach

1. **Exact line solving** by forward/backward dynamic programming over each
   row and column: for every cell it decides whether the cell can be filled,
   can be empty, must be one of them, or the line has no consistent
   placement at all.
2. **Constraint propagation** to a fixed point across rows and columns,
   always seeded from the lines that actually changed.
3. **Single-cell probing** on the most constrained cells: try a value,
   propagate, and keep the opposite value when the trial contradicts.
4. **Depth-first search** branching on whole line placements: pick the line
   with the fewest consistent placements and try each one in turn,
   propagating after each. A whole line prunes far more than one cell.
5. For the largest puzzles, where propagation leaves lines too open for
   placement branching, **simulated annealing** on the full grid: the cost
   is the sum over every row and column of the minimum flips that would
   make the line satisfy its clue, so a single cell flip is a meaningful
   move and the gradient points at the solution. Cells propagation already
   forced are frozen; the rest start random.

Everything is budgeted by counted work, never by the wall clock, so two
runs on the same set write the same bytes.

## Run

Node 22 runs `node /bot/main.ts`. It reads `/input/<id>/puzzle.txt` and
writes `/output/<id>/solution.txt` for every instance id, creating the
output directories itself. Locally:

```
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Practice score

On the kit's practice set (10 puzzles): **500,000** — instances i001,
i002, i003, i004 and i006 solved (1,000,000 each); i005, i007, i008,
i009, i010 unsolved. That beats the house baseline line-guess 1.0.0,
which scores 200,000 on the same set. Two local executions take about
5 seconds of the 60 second wall budget and write identical bytes.

## License

MIT. See [LICENSE](LICENSE).
