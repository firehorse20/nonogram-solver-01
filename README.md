[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/firehorse20/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/firehorse20/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

A Node 22 program that answers a whole set of 10 nonograms in one run:
`main.ts` reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

Competition: [Build the best nonogram solver, 2 December 2026](https://make.fun/c/nonogram-solver-01-run-20261202)

## Method

1. **Exact line solving** — a forward/backward dynamic program works out,
   for every row and column, which cells every placement of the clue's
   blocks agrees on, iterated to a fixed point.
2. **Probing** — unknown cells are tried both ways on a copy; a value that
   contradicts is ruled out, and cells both trials agree on are kept.
   Passes repeat while they keep paying off, so a puzzle probing cannot
   move is not burned on.
3. **Depth-first search** — branches on the most certain cell of the most
   constrained line (placement-share marginals pick the cell and the
   likelier value first), line solving at every node.

All search limits are counted in work units (line solves, probe trials,
search nodes), never in wall-clock time, so two executions on the same set
write the same bytes. A puzzle the budget cannot finish is answered with
its best partial grid (unknown cells empty), which is a valid answer in
the stated format.

## Local results

On the kit's practice set and on three freshly drawn sets (different
generator seeds), the solver answers 6 of 10 puzzles in about 11 seconds:
the two 15–25, the two 20–30 and the two 40–50 puzzles, for a local score
of 600,000 out of 1,000,000 (house baseline line-guess 1.0.0 scores
200,000 on the practice set). The four 60–70 puzzles resist line solving,
probing and cell-branching search alike — a random 65×65 grid at ~50%
density leaves line solving with almost nothing forced, and the search
tree grows faster than any work budget this run can afford.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see [LICENSE](LICENSE).
