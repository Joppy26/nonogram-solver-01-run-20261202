// Nonogram solver: exact line solving by dynamic programming, propagation to
// a fixed point, full probing (every unknown cell tried both ways; a value
// that contradicts is ruled out and the other trial's whole grid is adopted,
// cells both trials agree on are forced), then depth-first search branching
// on single cells.
// Deterministic: every decision is ordered, every budget is counted in work
// units (line solves), never in wall-clock time. No randomness, no clock reads.

import * as fs from "node:fs";
import * as path from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Status = "solved" | "stuck" | "contradiction" | "over";

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

// Work budgets. One unit is one line solve. Deterministic by construction.
const GLOBAL_WORK_BUDGET = 450000;
const PER_INSTANCE_WORK_BUDGET = 350000;

let workUsed = 0;

/**
 * Scratch tables for one line. fwd[j][i] is 1 when the first j blocks fit
 * inside cells [0, i); bwd[j][i] is 1 when blocks j..k-1 fit inside [i, L).
 * The tables are reused across lines; build() clears them first, because a
 * line of a different length uses a different stride and entries build()
 * never writes (fwd[j*W], bwd[j*W+L]) would otherwise leak stale values.
 */
class LineTables {
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  canEmpty: Uint8Array;
  fillDiff: Int32Array;

  constructor(maxL: number, maxK: number) {
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.fillDiff = new Int32Array(maxL + 1);
  }

  noEmpty(a: number, b: number): boolean {
    return this.emptyBefore[b] - this.emptyBefore[a] === 0;
  }
  noFilled(a: number, b: number): boolean {
    return this.filledBefore[b] - this.filledBefore[a] === 0;
  }

  /** Build fwd/bwd for `line` against `clue`. False when no arrangement fits. */
  build(line: Int8Array, clue: number[]): boolean {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    this.fwd.fill(0);
    this.bwd.fill(0);
    for (let i = 0; i < L; i++) {
      this.emptyBefore[i + 1] = this.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledBefore[i + 1] = this.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const fwd = this.fwd;
    for (let i = 0; i <= L; i++) fwd[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && this.noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W + L] !== 1) return false;
    const bwd = this.bwd;
    for (let i = 0; i <= L; i++) bwd[k * W + i] = this.noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && this.noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  /**
   * Solve the line exactly: write into `out` the value of every cell all
   * arrangements agree on (UNKNOWN where they disagree). False on contradiction.
   * Assumes build() just succeeded.
   */
  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    this.canEmpty.fill(0, 0, L);
    this.fillDiff.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          this.canEmpty[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (!right) continue;
        this.fillDiff[s]++;
        this.fillDiff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fillDiff[c];
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

class Solver {
  p: Puzzle;
  tables: LineTables;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  budget: number;
  limit: number;
  overLimit: boolean;
  aborted: boolean;
  solution: Int8Array | null;
  trail: number[];

  constructor(p: Puzzle) {
    this.p = p;
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    const maxL = Math.max(p.width, p.height);
    this.tables = new LineTables(maxL, maxK);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.rowDirty = new Uint8Array(p.height);
    this.colDirty = new Uint8Array(p.width);
    this.budget = 0;
    this.limit = 0;
    this.overLimit = false;
    this.aborted = false;
    this.solution = null;
    this.trail = [];
  }

  /** One line solve against the grid; charges work; false on contradiction. */
  solveLineInto(line: Int8Array, clue: number[], out: Int8Array): boolean {
    if (workUsed >= this.limit) {
      this.overLimit = true;
      return false;
    }
    workUsed++;
    if (!this.tables.build(line, clue)) return false;
    return this.tables.solve(line, clue, out);
  }

  /**
   * Propagate to a fixed point. Grid is modified in place. When `seedCell`
   * is given, only that cell's row and column start dirty (a trial step);
   * otherwise every line starts dirty.
   */
  propagate(grid: Int8Array, seedCell: number = -1): Status {
    const { width: W, height: H } = this.p;
    this.trail.length = 0;
    if (seedCell >= 0) {
      this.rowDirty.fill(0);
      this.colDirty.fill(0);
      this.rowDirty[(seedCell / W) | 0] = 1;
      this.colDirty[seedCell % W] = 1;
    } else {
      this.rowDirty.fill(1);
      this.colDirty.fill(1);
    }
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLineInto(this.rowBuf, this.p.rows[y], this.rowOut)) {
          return this.overLimit ? "over" : "contradiction";
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            this.trail.push(y * W + x);
            this.colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLineInto(this.colBuf, this.p.cols[x], this.colOut)) {
          return this.overLimit ? "over" : "contradiction";
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            this.trail.push(y * W + x);
            this.rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return "stuck";
    return verifyPuzzle(this.p, grid) ? "solved" : "contradiction";
  }

  /**
   * One trial: `grid` copied, `cell` set to `value`, propagated from that
   * cell only, within the instance budget. Returns the trial grid and status.
   */
  trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status; trail: number[] } {
    const g = grid.slice();
    g[cell] = value;
    this.limit = this.budget;
    this.overLimit = false;
    const status = this.propagate(g, cell);
    // The trial cell itself is the first change; record it in the trail.
    const trail = this.trail.slice();
    trail.unshift(cell);
    if (status === "over" || this.overLimit) return { grid: g, status: "over", trail };
    return { grid: g, status, trail };
  }

  /**
   * Full probing: line solving, then every unknown cell tried both ways. A
   * value that contradicts is ruled out (the other trial's whole grid is
   * adopted); cells both trials agree on are forced. Repeats while any pass
   * moves something. Mutates `grid`. Returns "solved" (solution stored),
   * "contradiction", "over" (instance budget hit) or "stuck".
   */
  probe(grid: Int8Array): Status {
    const st0 = this.propagate(grid);
    if (st0 !== "stuck") {
      if (st0 === "solved") this.solution = grid.slice();
      if (st0 === "over") this.aborted = true;
      return st0;
    }
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === "solved") {
          this.solution = a.grid;
          return "solved";
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === "solved" && a.status === "contradiction") {
          this.solution = b.grid;
          return "solved";
        }
        if (a.status === "over" || b.status === "over") {
          this.aborted = true;
          return "over";
        }
        if (a.status === "contradiction" && b.status === "contradiction") {
          return "contradiction";
        }
        let changed = false;
        if (a.status === "contradiction") {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === "contradiction") {
          grid.set(a.grid);
          changed = true;
        } else {
          // Only cells a trial decided can be agreed on; walk trial a's
          // trail instead of the whole grid.
          for (const i of a.trail) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const st = this.propagate(grid);
            if (st === "solved") {
              this.solution = grid.slice();
              return "solved";
            }
            if (st !== "stuck") {
              if (st === "over") this.aborted = true;
              return st;
            }
          }
        }
        if (changed) moved = true;
      }
    }
    return "stuck";
  }

  /** The unknown cell to branch on: first unknown cell of the line with the fewest unknown cells. */
  branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    const colUnk = new Int32Array(W);
    const colFirst = new Int32Array(W).fill(-1);
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          colUnk[x]++;
          if (colFirst[x] < 0) colFirst[x] = y * W + x;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      if (colUnk[x] > 0 && colUnk[x] < bestCount) {
        bestCount = colUnk[x];
        best = colFirst[x];
      }
    }
    return best;
  }

  /** Depth-first search from `grid` (modified in place on the path). */
  dfs(grid: Int8Array): boolean {
    if (this.aborted || this.solution !== null) return this.solution !== null;
    this.limit = this.budget;
    const st = this.probe(grid);
    if (st === "solved") return true;
    if (st === "over") {
      this.aborted = true;
      return false;
    }
    if (st === "contradiction") return false;

    // Still stuck: branch on one cell.
    const cell = this.branchCell(grid);
    if (cell < 0) return false;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      if (this.dfs(g)) return true;
      if (this.aborted) return false;
    }
    return false;
  }

  /** Solve; returns the solved grid, or the propagated partial grid on failure. */
  run(budget: number): Int8Array {
    const grid = new Int8Array(this.p.width * this.p.height);
    this.budget = budget;
    this.limit = budget;
    this.dfs(grid);
    if (this.solution !== null) return this.solution;
    // Fallback: best effort — propagate once more from scratch and keep
    // whatever the line solver settled, unknowns written as empty.
    const g2 = new Int8Array(this.p.width * this.p.height);
    this.aborted = false;
    this.budget = Math.min(workUsed + 2000, GLOBAL_WORK_BUDGET);
    this.limit = this.budget;
    this.propagate(g2);
    return g2;
  }
}

/** Whether a complete grid satisfies every clue. */
function verifyPuzzle(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid, y * W, W, 1), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!sameClue(lineClue(grid, x, H, W), p.cols[x])) return false;
  }
  return true;
}

function lineClue(grid: Int8Array, start: number, len: number, step: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split("\n").map((s) => s.trim()).filter((s) => s.length > 0);
  const [w, h] = lines[0].split(/\s+/).map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) {
    const t = lines[1 + y].trim();
    rows.push(t === "0" ? [] : t.split(/\s+/).map(Number));
  }
  for (let x = 0; x < w; x++) {
    const t = lines[1 + h + x].trim();
    cols.push(t === "0" ? [] : t.split(/\s+/).map(Number));
  }
  return { width: w, height: h, rows, cols };
}

function render(grid: Int8Array, p: Puzzle): string {
  const parts: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = "";
    for (let x = 0; x < p.width; x++) {
      row += grid[y * p.width + x] === FILLED ? "#" : ".";
    }
    parts.push(row);
  }
  return parts.join("\n") + "\n";
}

function main(): void {
  // The harness mounts the instance's input and output directories and names
  // them in the environment (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR); in the
  // container they are /input and /output. The paths are only where files
  // live, never a source of variation in the answers.
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = fs
    .readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  for (let n = 0; n < ids.length; n++) {
    const id = ids[n];
    const puzzlePath = path.join(inputDir, id, "puzzle.txt");
    let text: string;
    try {
      text = fs.readFileSync(puzzlePath, "utf8");
    } catch {
      continue;
    }
    const puzzle = parsePuzzle(text);
    // Each instance may use up to its cap or whatever the global budget
    // still holds, whichever is less. Small and medium instances come first
    // and take what they need; the hard ones at the end share the rest.
    const budget = Math.min(workUsed + PER_INSTANCE_WORK_BUDGET, GLOBAL_WORK_BUDGET);
    const solver = new Solver(puzzle);
    const grid = solver.run(budget);
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, "solution.txt"), render(grid, puzzle), "utf8");
  }
}

main();
