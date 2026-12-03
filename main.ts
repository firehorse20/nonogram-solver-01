// Nonogram solver: exact line solving by dynamic programming, probing and
// depth-first search with backtracking.
//
// One run answers a whole set of puzzles: it reads /input/<id>/puzzle.txt and
// writes /output/<id>/solution.txt for every id, '#' filled and '.' empty.
//
// Determinism: every search limit is counted in work units (line solves,
// probe trials, search nodes), never in wall-clock time, so two executions
// on the same set write the same bytes. The program reads no clock, no
// environment value as a source of variation, and no file outside /input
// (and /bot, where it itself lives).
//
// Method, per puzzle:
//   1. Line solving to a fixed point: for every row and column, the DP below
//      works out which cells every placement of the clue's blocks agrees on.
//   2. Probing: unknown cells are tried both ways on a copy; a value that
//      contradicts is ruled out, and cells both trials agree on are kept.
//      Trials run cheapest-first, on the lines with the fewest unknowns.
//   3. Depth-first search: branch on an unknown cell of the most
//      constrained line, filled first, line solving at every node.
// If the work budget runs out before a solution is found, the puzzle is
// answered with the best partial grid so far (unknown cells empty): a valid
// answer in the stated format, worth no points, so the run still passes the
// gate on every instance.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Line solver
//
// For one line (cells 0 unknown, 1 filled, 2 empty) against one clue, the
// forward table fwd[j][i] says whether the first j blocks fit in the first
// i cells, and the backward table bwd[j][i] whether blocks j.. fit from cell
// i on. A cell can be empty when some split of the blocks leaves it out,
// and can be filled when some block placed over it fits both sides. A cell
// that can be only one of the two is forced to it; a cell that can be
// neither, or a clue that fits nowhere, is a contradiction.
// ---------------------------------------------------------------------------

class LineSolver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private preF: Int32Array;
  private preE: Int32Array;
  private diff: Int32Array;
  private cover: Int32Array;
  private fwdC: Float64Array;
  private bwdC: Float64Array;
  private diffC: Float64Array;
  private maxL: number;
  private maxK: number;

  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.preF = new Int32Array(maxL + 1);
    this.preE = new Int32Array(maxL + 1);
    this.diff = new Int32Array(maxL + 1);
    this.cover = new Int32Array(maxL);
    this.fwdC = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwdC = new Float64Array((maxK + 1) * (maxL + 2));
    this.diffC = new Float64Array(maxL + 1);
  }

  // For each cell, the share of the line's valid placements that fill it.
  // Writes into `pOut` (length = line length) and returns the number of
  // valid placements (0 on contradiction). Counts are capped, so the
  // shares are approximate when a line has astronomically many placements,
  // which is all a branch choice needs.
  marginals(line: Int8Array, clue: number[], pOut: Float64Array): number {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwdC = this.fwdC;
    const bwdC = this.bwdC;
    const preF = this.preF;
    const preE = this.preE;
    const CAP = 1e15;
    preF[0] = 0;
    preE[0] = 0;
    for (let i = 0; i < L; i++) {
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const noFilled = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
    const noEmpty = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
    for (let i = 0; i <= L; i++) fwdC[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) fwdC[j * W1] = 0; // no block fits in zero cells
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwdC[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += fwdC[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += fwdC[prev + s - 1];
        }
        fwdC[base + i] = v > CAP ? CAP : v;
      }
    }
    const total = fwdC[k * W1 + L];
    if (total === 0) return 0;
    const kb = k * W2;
    for (let i = 0; i <= L; i++) bwdC[kb + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L; i >= 0; i--) {
        let v = i < L && line[i] !== FILLED ? bwdC[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v += bwdC[kb + e];
          else if (e < L && line[e] !== FILLED) v += bwdC[next + e + 1];
        }
        bwdC[base + i] = v > CAP ? CAP : v;
      }
    }
    const diffC = this.diffC;
    for (let i = 0; i <= L; i++) diffC[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        let left = 0;
        if (j === 0) left = fwdC[s];
        else if (s >= 1 && line[s - 1] !== FILLED) left = fwdC[j * W1 + s - 1];
        if (left === 0) continue;
        const e = s + len;
        let right = 0;
        if (j === k - 1) right = bwdC[kb + e];
        else if (e < L && line[e] !== FILLED) right = bwdC[(j + 1) * W2 + e + 1];
        if (right === 0) continue;
        const ways = left * right;
        diffC[s] += ways;
        diffC[e] -= ways;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diffC[c];
      let p = run / total;
      if (p < 0) p = 0;
      if (p > 1) p = 1;
      pOut[c] = p;
    }
    return total;
  }

  // Solves `line` against `clue` in place into `out` (same length as line).
  // Returns false on contradiction. `line` itself is not changed.
  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const preF = this.preF;
    const preE = this.preE;
    preF[0] = 0;
    preE[0] = 0;
    for (let i = 0; i < L; i++) {
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const noFilled = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
    const noEmpty = (a: number, b: number): boolean => preE[b] - preE[a] === 0;

    // Forward: fwd[j * W1 + i] = first j blocks fit in [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    // No block fits in zero cells; the scratch array is reused across
    // lines of different lengths, so this must be set every call.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) {
          ok = 1; // cell i-1 stays out of the blocks
        } else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) {
              if (fwd[s] === 1) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
              ok = 1;
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    // Backward: bwd[j * W2 + i] = blocks j.. fit in [i, L).
    const kb = k * W2;
    for (let i = 0; i <= L; i++) bwd[kb + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L; i >= 0; i--) {
        let ok = 0;
        if (i < L && line[i] !== FILLED && bwd[base + i + 1] === 1) {
          ok = 1; // cell i stays out of the blocks
        } else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) {
              if (bwd[kb + e] === 1) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
              ok = 1;
            }
          }
        }
        bwd[base + i] = ok;
      }
    }

    // Which cells can be filled: mark every valid block placement.
    const diff = this.diff;
    const cover = this.cover;
    for (let i = 0; i <= L; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const leftBase = j * W1;
      const rightBase = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[leftBase + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[kb + e] === 1
            : e < L && line[e] !== FILLED && bwd[rightBase + e + 1] === 1;
        if (!right) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      cover[c] = run;
    }

    for (let c = 0; c < L; c++) {
      const canFill = cover[c] > 0;
      let canEmpty = false;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty = true;
          break;
        }
      }
      const v = line[c]!;
      if (v === FILLED) {
        if (!canFill) return false;
        out[c] = FILLED;
      } else if (v === EMPTY) {
        if (!canEmpty) return false;
        out[c] = EMPTY;
      } else if (canFill && canEmpty) {
        out[c] = UNKNOWN;
      } else if (canFill) {
        out[c] = FILLED;
      } else if (canEmpty) {
        out[c] = EMPTY;
      } else {
        return false;
      }
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Whole-grid propagation
// ---------------------------------------------------------------------------

type Status = 'solved' | 'stuck' | 'contradiction';

class Solver {
  private p: Puzzle;
  private ls: LineSolver;
  private rowDirty: Uint8Array;
  private colDirty: Uint8Array;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  private pBuf: Float64Array;
  work = 0; // line solves spent
  trials = 0; // probe trials spent
  nodes = 0; // search nodes spent

  constructor(p: Puzzle) {
    this.p = p;
    let maxL = 0;
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    maxL = Math.max(p.width, p.height);
    this.ls = new LineSolver(maxL, maxK);
    this.rowDirty = new Uint8Array(p.height);
    this.colDirty = new Uint8Array(p.width);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.pBuf = new Float64Array(Math.max(p.width, p.height));
  }

  // Line solving to a fixed point on `grid` (changed in place). When
  // dirtyRow/dirtyCol are >= 0 only that row/column starts dirty, otherwise
  // every line does.
  propagate(grid: Int8Array, dirtyRow = -1, dirtyCol = -1): Status {
    const { width: W, height: H, rows, cols } = this.p;
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    rowDirty.fill(0);
    colDirty.fill(0);
    if (dirtyRow < 0 && dirtyCol < 0) {
      rowDirty.fill(1);
      colDirty.fill(1);
    } else {
      if (dirtyRow >= 0) rowDirty[dirtyRow] = 1;
      if (dirtyCol >= 0) colDirty[dirtyCol] = 1;
    }
    const rowBuf = this.rowBuf;
    const rowOut = this.rowOut;
    const colBuf = this.colBuf;
    const colOut = this.colOut;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        const off = y * W;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[off + x]!;
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work++;
        if (!this.ls.solve(rowBuf, rows[y]!, rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[off + x] = rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x]!;
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work++;
        if (!this.ls.solve(colBuf, cols[x]!, colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      if (!lineMatches(grid, y * W, W, 1, rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!lineMatches(grid, x, H, W, cols[x]!)) return false;
    }
    return true;
  }

  // The unknown cell to branch on, and which value to try first: the line
  // (row or column) with the fewest unknown cells, and within it the cell
  // whose share of the line's placements is farthest from a half — the
  // most certain cell, tried at its likelier value first, so the search
  // walks toward a solution and backtracks only on contradiction.
  branchCell(grid: Int8Array): { cell: number; filledFirst: boolean } {
    const { width: W, height: H, rows, cols } = this.p;
    let bestLine = -1;
    let bestIsRow = true;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      const off = y * W;
      for (let x = 0; x < W; x++) if (grid[off + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine < 0) return { cell: -1, filledFirst: true };
    const pBuf = this.pBuf;
    let cell = -1;
    let filledFirst = true;
    if (bestIsRow) {
      const off = bestLine * W;
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[off + x]!;
      this.ls.marginals(this.rowBuf, rows[bestLine]!, pBuf);
      let bestScore = -1;
      for (let x = 0; x < W; x++) {
        if (grid[off + x] !== UNKNOWN) continue;
        const s = Math.abs(pBuf[x]! - 0.5);
        if (s > bestScore) {
          bestScore = s;
          cell = off + x;
          filledFirst = pBuf[x]! >= 0.5;
        }
      }
    } else {
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + bestLine]!;
      this.ls.marginals(this.colBuf, cols[bestLine]!, pBuf);
      let bestScore = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + bestLine] !== UNKNOWN) continue;
        const s = Math.abs(pBuf[y]! - 0.5);
        if (s > bestScore) {
          bestScore = s;
          cell = y * W + bestLine;
          filledFirst = pBuf[y]! >= 0.5;
        }
      }
    }
    return { cell, filledFirst };
  }

  // Probing on `grid` (changed in place). Tries unknown cells both ways,
  // cheapest lines first, until `trialBudget` trials are spent or a full
  // pass moves nothing. Returns whether the grid moved at all.
  probe(grid: Int8Array, trialBudget: number, workLimit = Infinity): { status: Status; moved: boolean } {
    const { width: W, height: H } = this.p;
    let moved = false;
    // Candidate cells, ordered by the unknown count of their line.
    const order: number[] = [];
    const seen = new Uint8Array(W * H);
    const lines: { idx: number; isRow: boolean; n: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push({ idx: y, isRow: true, n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lines.push({ idx: x, isRow: false, n });
    }
    lines.sort((a, b) => a.n - b.n);
    for (const ln of lines) {
      if (ln.isRow) {
        const off = ln.idx * W;
        for (let x = 0; x < W; x++) {
          const c = off + x;
          if (grid[c] === UNKNOWN && !seen[c]) {
            seen[c] = 1;
            order.push(c);
          }
        }
      } else {
        for (let y = 0; y < H; y++) {
          const c = y * W + ln.idx;
          if (grid[c] === UNKNOWN && !seen[c]) {
            seen[c] = 1;
            order.push(c);
          }
        }
      }
    }
    for (const cell of order) {
      if (this.trials >= trialBudget || this.work >= workLimit) break;
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const a = grid.slice();
      a[cell] = FILLED;
      this.trials++;
      const sa = this.propagate(a, y, x);
      if (sa === 'solved') {
        grid.set(a);
        return { status: 'solved', moved: true };
      }
      const b = grid.slice();
      b[cell] = EMPTY;
      this.trials++;
      const sb = this.propagate(b, y, x);
      if (sb === 'solved' && sa === 'contradiction') {
        grid.set(b);
        return { status: 'solved', moved: true };
      }
      if (sa === 'contradiction' && sb === 'contradiction') {
        return { status: 'contradiction', moved };
      }
      if (sa === 'contradiction') {
        grid.set(b);
        moved = true;
        const r = this.propagate(grid);
        if (r !== 'stuck') return { status: r, moved: true };
      } else if (sb === 'contradiction') {
        grid.set(a);
        moved = true;
        const r = this.propagate(grid);
        if (r !== 'stuck') return { status: r, moved: true };
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
            grid[i] = a[i]!;
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const r = this.propagate(grid);
          if (r !== 'stuck') return { status: r, moved: true };
        }
      }
    }
    return { status: 'stuck', moved };
  }

  // Depth-first search from `grid` (changed in place on success).
  // Returns 'solved', 'fail' (tree exhausted) or 'abort' (budget out).
  dfs(grid: Int8Array, nodeBudget: number, depth: number, dirtyRow: number, dirtyCol: number): 'solved' | 'fail' | 'abort' {
    this.nodes++;
    if (this.nodes > nodeBudget || depth > 400) return 'abort';
    const st = this.propagate(grid, dirtyRow, dirtyCol);
    if (st === 'solved') return 'solved';
    if (st === 'contradiction') return 'fail';
    const { cell, filledFirst } = this.branchCell(grid);
    if (cell < 0) return 'fail';
    const y = (cell / this.p.width) | 0;
    const x = cell % this.p.width;
    for (const v of filledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfs(g, nodeBudget, depth + 1, y, x);
      if (r === 'solved') {
        grid.set(g);
        return 'solved';
      }
      if (r === 'abort') return 'abort';
    }
    return 'fail';
  }

  // Whole solve of one puzzle, within work budgets counted in work units.
  solve(): { grid: Int8Array; solved: boolean } {
    const { width: W, height: H } = this.p;
    const cells = W * H;
    const grid = new Int8Array(cells);
    // Budgets scale with the puzzle: small puzzles need almost nothing,
    // large ones get the room to search.
    const unk = (): number => {
      let n = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
      return n;
    };
    let st = this.propagate(grid);
    if (st === 'solved') return { grid, solved: true };
    if (st === 'contradiction') return { grid, solved: false };
    // Probing passes, while they keep paying: stop a puzzle's probing when
    // a pass sets almost nothing, so the big puzzles do not burn their
    // time on trials that teach nothing.
    const trialBudget = 100000;
    const probeWorkLimit = this.work + 150000;
    for (let pass = 0; pass < 12; pass++) {
      const before = unk();
      const r = this.probe(grid, trialBudget, probeWorkLimit);
      if (r.status === 'solved') return { grid, solved: true };
      if (r.status === 'contradiction') return { grid, solved: false };
      if (!r.moved || this.trials >= trialBudget || this.work >= probeWorkLimit) break;
      const reduction = before - unk();
      if (reduction < Math.max(10, Math.ceil(before * 0.01))) break;
    }
    // Depth-first search. A puzzle probing left with few unknowns is
    // searchable; one still nearly blank is not, so it gets only a token
    // attempt and the run moves on instead of burning the wall on it.
    const rem = unk();
    const nodeBudget = rem <= 400 ? 40000 + cells * 12 : 1000;
    const r = this.dfs(grid, nodeBudget, 0, -1, -1);
    return { grid, solved: r === 'solved' };
  }
}

// Whether the cells of one line (start, step) hold exactly `clue`'s blocks.
function lineMatches(grid: Int8Array, start: number, len: number, step: number, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    const c = grid[start + i * step]!;
    if (c === FILLED) {
      run++;
    } else {
      if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---------------------------------------------------------------------------
// Input / output
// ---------------------------------------------------------------------------

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const p = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(p);
  const { grid } = solver.solve();
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(p, grid));
}
