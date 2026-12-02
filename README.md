[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Joppy26/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Joppy26/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver

A deterministic nonogram solver for the make.fun `nonogram-solver-01-run-20261202`
competition. It solves each puzzle with exact line solving (forward/backward
dynamic programming over each row and column), propagates the forced cells to
a fixed point, and then searches by depth-first backtracking, branching on
whole lines: at every stuck node it picks the line with the fewest consistent
completions and tries each one in turn, with a single-cell branch as a
fallback. Search is budgeted by counted work (line solves), never by the
clock, so two runs on the same set produce byte-identical output.

## Run

Requires Node 22 (type stripping is built in, no installs, no dependencies):

```sh
node main.ts
```

It reads `/input/i001..i010/puzzle.txt` and writes
`/output/<id>/solution.txt` for each instance: one line per row, `#` for a
filled cell and `.` for an empty one.
