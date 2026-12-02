// Nonogram solver — an original implementation written for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Approach, from first principles:
//   1. Exact line solving by forward/backward dynamic programming over each
//      row and column: for every cell it decides whether the cell can be
//      filled, can be empty, must be one of them, or the line has no
//      consistent placement at all.
//   2. Constraint propagation to a fixed point across rows and columns,
//      always seeded from the lines that actually changed.
//   3. Single-cell probing on the most constrained cells: try a value,
//      propagate, and keep the opposite value when the trial contradicts.
//   4. Depth-first search branching on whole line placements: pick the
//      line with the fewest consistent placements and try each one in turn,
//      propagating after each. A whole line prunes far more than one cell.
//   5. For the largest puzzles, where propagation leaves lines too open
//      for placement branching, simulated annealing on the full grid
//      (cost = sum over rows and columns of the minimum flips that would
//      make the line satisfy its clue).
//
// Everything is budgeted by counted work, never by the wall clock, so two
// runs on the same set write the same bytes. Node 22 runs this file as
// node /bot/main.ts; it uses only node:fs and node:path.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then one clue line
//         per row, then one per column; an empty clue is the line "0").
// Output: /output/<id>/solution.txt, one line per row of '#' and '.'.
//
// Usage (local): MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out
//                node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets. One "unit" is one line-solve DP call. The
// grader gives the whole set 60 seconds on 1 CPU; a run past the wall
// earns nothing on any instance, so the total budget is capped globally
// and each puzzle's share is bounded. Calibrated so a local practice run
// finishes in roughly half the wall.
const MAX_TOTAL_LINE_SOLVES = 900000;
const MAX_LINE_SOLVES_PER_PUZZLE = 250000;
const MAX_PROBES_PER_PUZZLE = 400;
const MAX_SEARCH_NODES_PER_PUZZLE = 20000;
const MAX_PLACEMENTS_PER_LINE = 256;

class Budget {
  constructor() {
    this.lineSolves = 0; // this puzzle
    this.totalLineSolves = 0; // the whole set
    this.probes = 0;
    this.nodes = 0;
  }
  get exhausted() {
    return (
      this.lineSolves >= MAX_LINE_SOLVES_PER_PUZZLE ||
      this.totalLineSolves >= MAX_TOTAL_LINE_SOLVES
    );
  }
}

/**
 * Parse one puzzle.txt into { width, height, rows, cols } where rows/cols
 * are arrays of clue arrays (block lengths, [] for an empty clue).
 */
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (line) => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/**
 * Exact line solve.
 *
 * values: Int8Array-like of length n with UNKNOWN/FILLED/EMPTY.
 * clues:  block lengths for this line.
 * out:    Int8Array of length n; cells the line forces are written as
 *         FILLED or EMPTY, the rest stay UNKNOWN.
 *
 * Returns 'ok' (out holds the forced cells), 'contradiction' (no placement
 * of the clues is consistent with the known cells), or 'unchanged'.
 *
 * Method: forward reachability fwd[b][i] (first b blocks placed inside the
 * first i cells, the gap after block b-1 already consumed) and backward
 * reachability bwd[b][i] (blocks b..k-1 can be completed from position i).
 * A cell can be empty when some reachable state skips it, or when it is
 * the mandatory gap cell right after a block; it can be filled when some
 * reachable placement of a block covers it. A cell forced one way and
 * impossible the other is deduced.
 */
function solveLine(values, clues, n, out, scratch) {
  const k = clues.length;
  const stride = n + 1;
  const fwd = scratch.fwd;
  const bwd = scratch.bwd;
  // Clear only the region we use: (k+1) rows of stride entries.
  fwd.fill(0, 0, (k + 1) * stride);
  bwd.fill(0, 0, (k + 1) * stride);

  // Forward pass.
  fwd[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= k; b++) {
      if (!fwd[b * stride + i]) continue;
      // Leave cell i empty.
      if (i < n && values[i] !== FILLED) fwd[b * stride + i + 1] = 1;
      // Start block b at cell i.
      if (b < k) {
        const len = clues[b];
        const end = i + len;
        if (end <= n) {
          let ok = true;
          for (let j = i; j < end; j++) {
            if (values[j] === EMPTY) { ok = false; break; }
          }
          if (ok) {
            if (b === k - 1) {
              fwd[(b + 1) * stride + end] = 1;
            } else if (end < n && values[end] !== FILLED) {
              // One empty gap cell after the block.
              fwd[(b + 1) * stride + end + 1] = 1;
            }
          }
        }
      }
    }
  }

  // Backward pass: bwd[k][i] is true when cells [i, n) can all stay empty.
  for (let i = n; i >= 0; i--) {
    bwd[k * stride + i] = i === n ? 1 : (values[i] !== FILLED && bwd[k * stride + i + 1] ? 1 : 0);
  }
  for (let b = k - 1; b >= 0; b--) {
    for (let i = n; i >= 0; i--) {
      let v = 0;
      // Leave cell i empty.
      if (i < n && values[i] !== FILLED && bwd[b * stride + i + 1]) v = 1;
      // Start block b at cell i.
      if (!v && b < k) {
        const len = clues[b];
        const end = i + len;
        if (end <= n) {
          let ok = true;
          for (let j = i; j < end; j++) {
            if (values[j] === EMPTY) { ok = false; break; }
          }
          if (ok) {
            if (b === k - 1) {
              if (bwd[(b + 1) * stride + end]) v = 1;
            } else if (end < n && values[end] !== FILLED && bwd[(b + 1) * stride + end + 1]) {
              v = 1;
            }
          }
        }
      }
      bwd[b * stride + i] = v;
    }
  }

  if (!bwd[0]) return 'contradiction';

  // Which cells can be filled: mark every cell covered by a viable block
  // placement with a difference array.
  const fillMark = scratch.fillMark;
  fillMark.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      if (!fwd[b * stride + s]) continue;
      let ok = true;
      for (let j = s; j < s + len; j++) {
        if (values[j] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      const end = s + len;
      if (b === k - 1) {
        if (!bwd[(b + 1) * stride + end]) continue;
      } else {
        if (end >= n || values[end] === FILLED || !bwd[(b + 1) * stride + end + 1]) continue;
      }
      fillMark[s] += 1;
      fillMark[end] -= 1;
    }
  }

  let changed = false;
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += fillMark[i];
    const canFill = run > 0;
    let canEmpty = false;
    for (let b = 0; b <= k; b++) {
      if (fwd[b * stride + i] && values[i] !== FILLED && bwd[b * stride + i + 1]) {
        canEmpty = true;
        break;
      }
    }
    // Gap case: cell i is the mandatory empty cell right after a block.
    // The forward pass consumes that gap inside the block transition, so
    // no reachable state (b, i) ever names it as a skipped cell; check the
    // block that ends exactly at i directly.
    if (!canEmpty && values[i] !== FILLED) {
      for (let b = 1; b < k; b++) {
        const len = clues[b - 1];
        const s = i - len;
        if (s < 0) continue;
        if (!fwd[(b - 1) * stride + s]) continue;
        let ok = true;
        for (let j = s; j < i; j++) {
          if (values[j] === EMPTY) { ok = false; break; }
        }
        if (ok && bwd[b * stride + i + 1]) { canEmpty = true; break; }
      }
    }
    let forced = UNKNOWN;
    if (canFill && !canEmpty) forced = FILLED;
    else if (canEmpty && !canFill) forced = EMPTY;
    else if (!canFill && !canEmpty) return 'contradiction';
    if (forced !== UNKNOWN && values[i] === UNKNOWN) {
      out[i] = forced;
      changed = true;
    }
  }
  return changed ? 'ok' : 'unchanged';
}

/**
 * Enumerate the consistent placements of one line, up to `cap` of them.
 * Each placement is an Int8Array of length n (FILLED/EMPTY for the cells
 * the placement decides, UNKNOWN elsewhere is never written: a placement
 * writes every cell). Returns the placements, or null when more than `cap`
 * exist (the caller treats the line as too open to branch on).
 */
function enumeratePlacements(values, clues, n, cap) {
  const k = clues.length;
  const out = [];
  const cur = new Int8Array(n);
  // Suffix minimum lengths, for pruning start positions.
  const minAfter = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) {
    minAfter[b] = minAfter[b + 1] + clues[b] + (b < k - 1 ? 1 : 0);
  }
  function rec(b, pos) {
    if (out.length > cap) return;
    if (b === k) {
      // Remaining cells must all be empty-able.
      for (let i = pos; i < n; i++) {
        if (values[i] === FILLED) return;
        cur[i] = EMPTY;
      }
      out.push(Int8Array.from(cur));
      return;
    }
    const len = clues[b];
    const lastStart = n - minAfter[b];
    for (let s = pos; s <= lastStart; s++) {
      // Cells [pos, s) must be empty-able.
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (values[i] === FILLED) { ok = false; break; }
      }
      if (!ok) break;
      // Block cells must be fillable.
      for (let j = s; j < s + len; j++) {
        if (values[j] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      // Gap cell after a non-final block must be empty-able.
      const end = s + len;
      if (b < k - 1) {
        if (end >= n || values[end] === FILLED) continue;
      }
      for (let i = pos; i < s; i++) cur[i] = EMPTY;
      for (let j = s; j < end; j++) cur[j] = FILLED;
      if (b < k - 1) cur[end] = EMPTY;
      rec(b + 1, b < k - 1 ? end + 1 : end);
      if (out.length > cap) return;
    }
  }
  rec(0, 0);
  return out.length > cap ? null : out;
}

/**
 * A puzzle's mutable solving state.
 */
class Puzzle {
  constructor(parsed, scratch) {
    this.width = parsed.width;
    this.height = parsed.height;
    this.rows = parsed.rows;
    this.cols = parsed.cols;
    this.grid = new Int8Array(parsed.width * parsed.height);
    this.unknown = parsed.width * parsed.height;
    this.scratch = scratch;
  }

  static makeScratch(parsed) {
    const maxN = Math.max(parsed.width, parsed.height);
    let maxK = 0;
    for (const c of [...parsed.rows, ...parsed.cols]) maxK = Math.max(maxK, c.length);
    return {
      fwd: new Uint8Array((maxK + 1) * (maxN + 1)),
      bwd: new Uint8Array((maxK + 1) * (maxN + 1)),
      fillMark: new Int32Array(maxN + 1),
      line: new Int8Array(maxN),
      deduced: new Int8Array(maxN),
    };
  }

  clone() {
    const p = Object.create(Puzzle.prototype);
    p.width = this.width;
    p.height = this.height;
    p.rows = this.rows;
    p.cols = this.cols;
    p.grid = new Int8Array(this.grid);
    p.unknown = this.unknown;
    p.scratch = this.scratch;
    return p;
  }

  copyFrom(other) {
    this.grid.set(other.grid);
    this.unknown = other.unknown;
  }

  get(x, y) {
    return this.grid[y * this.width + x];
  }

  set(x, y, v) {
    const i = y * this.width + x;
    if (this.grid[i] === UNKNOWN) this.unknown--;
    this.grid[i] = v;
  }

  isSolved() {
    return this.unknown === 0;
  }

  /** Extract line `li` (rows 0..H-1, then cols H..H+W-1) into scratch.line. */
  readLine(li) {
    const { line } = this.scratch;
    if (li < this.height) {
      const y = li;
      for (let x = 0; x < this.width; x++) line[x] = this.grid[y * this.width + x];
      return { values: line, n: this.width, clues: this.rows[y] };
    }
    const x = li - this.height;
    for (let y = 0; y < this.height; y++) line[y] = this.grid[y * this.width + x];
    return { values: line, n: this.height, clues: this.cols[x] };
  }

  /** Write a full placement into line `li`. Returns cells changed. */
  writePlacement(li, placement, n) {
    let changed = 0;
    if (li < this.height) {
      const y = li;
      for (let x = 0; x < n; x++) {
        const v = placement[x];
        if (this.grid[y * this.width + x] === UNKNOWN) {
          this.grid[y * this.width + x] = v;
          this.unknown--;
          changed++;
        }
      }
    } else {
      const x = li - this.height;
      for (let y = 0; y < n; y++) {
        const v = placement[y];
        if (this.grid[y * this.width + x] === UNKNOWN) {
          this.grid[y * this.width + x] = v;
          this.unknown--;
          changed++;
        }
      }
    }
    return changed;
  }

  /** Write scratch.deduced back into line `li`; returns cells changed. */
  writeLine(li, deduced, n) {
    let changed = 0;
    if (li < this.height) {
      const y = li;
      for (let x = 0; x < n; x++) {
        const v = deduced[x];
        if (v !== UNKNOWN && this.grid[y * this.width + x] === UNKNOWN) {
          this.grid[y * this.width + x] = v;
          this.unknown--;
          changed++;
        }
      }
    } else {
      const x = li - this.height;
      for (let y = 0; y < n; y++) {
        const v = deduced[y];
        if (v !== UNKNOWN && this.grid[y * this.width + x] === UNKNOWN) {
          this.grid[y * this.width + x] = v;
          this.unknown--;
          changed++;
        }
      }
    }
    return changed;
  }

  /** Count unknown cells in line `li`. */
  unknownInLine(li) {
    let u = 0;
    if (li < this.height) {
      const y = li;
      for (let x = 0; x < this.width; x++) if (this.grid[y * this.width + x] === UNKNOWN) u++;
    } else {
      const x = li - this.height;
      for (let y = 0; y < this.height; y++) if (this.grid[y * this.width + x] === UNKNOWN) u++;
    }
    return u;
  }
}

/**
 * Propagate one line: solve it, apply deductions, and enqueue the crossing
 * lines whose cells changed. Returns 'ok', 'contradiction', or 'unchanged'.
 */
function propagateLine(puzzle, li, queue, inQueue, budget) {
  const { values, n, clues } = puzzle.readLine(li);
  const { deduced } = puzzle.scratch;
  deduced.fill(UNKNOWN, 0, n);
  budget.lineSolves++;
  budget.totalLineSolves++;
  const res = solveLine(values, clues, n, deduced, puzzle.scratch);
  if (res === 'contradiction') return 'contradiction';
  if (res === 'unchanged') return 'unchanged';
  const changed = puzzle.writeLine(li, deduced, n);
  if (changed > 0) {
    if (li < puzzle.height) {
      for (let x = 0; x < puzzle.width; x++) {
        const cj = puzzle.height + x;
        if (!inQueue[cj]) { queue.push(cj); inQueue[cj] = 1; }
      }
    } else {
      for (let y = 0; y < puzzle.height; y++) {
        if (!inQueue[y]) { queue.push(y); inQueue[y] = 1; }
      }
    }
  }
  return 'ok';
}

/**
 * Propagate to a fixed point. `seedLines` (optional) starts the queue;
 * without it every line is seeded. Returns 'solved', 'stuck', or
 * 'contradiction'.
 */
function propagate(puzzle, budget, seedLines) {
  const total = puzzle.height + puzzle.width;
  const queue = [];
  const inQueue = new Uint8Array(total);
  if (seedLines) {
    for (const li of seedLines) {
      if (!inQueue[li]) { queue.push(li); inQueue[li] = 1; }
    }
  } else {
    for (let li = 0; li < total; li++) { queue.push(li); inQueue[li] = 1; }
  }
  let head = 0;
  while (head < queue.length) {
    const li = queue[head++];
    inQueue[li] = 0;
    if (budget.exhausted) return 'stuck';
    const res = propagateLine(puzzle, li, queue, inQueue, budget);
    if (res === 'contradiction') return 'contradiction';
  }
  return puzzle.isSolved() ? 'solved' : 'stuck';
}

/**
 * Try setting cell (x, y) to `value` on a scratch copy and propagate,
 * seeded from that cell's row and column. Returns 'solved', 'stuck', or
 * 'contradiction'. On 'solved' the trial grid is copied into `target`.
 */
function trial(puzzle, x, y, value, budget, target) {
  const copy = puzzle.clone();
  copy.set(x, y, value);
  const res = propagate(copy, budget, [y, puzzle.height + x]);
  if (res === 'solved' && target) target.copyFrom(copy);
  return res;
}

/**
 * Probing round: walk unknown cells, most constrained lines first, trying
 * both values. A contradiction one way forces the other value. Returns
 * 'solved', 'stuck', or 'contradiction', plus whether any cell was forced.
 */
function probeRound(puzzle, budget) {
  const { width, height } = puzzle;
  // Order cells by their row's unknown count, then column's, ascending.
  const cells = [];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (puzzle.get(x, y) === UNKNOWN) cells.push([x, y]);
    }
  }
  const rowU = new Int32Array(height);
  const colU = new Int32Array(width);
  for (const [x, y] of cells) { rowU[y]++; colU[x]++; }
  cells.sort((a, b) => {
    const da = Math.min(rowU[a[1]], colU[a[0]]);
    const db = Math.min(rowU[b[1]], colU[b[0]]);
    return da - db || a[1] - b[1] || a[0] - b[0];
  });
  let deducedAny = false;
  for (const [x, y] of cells) {
    if (puzzle.get(x, y) !== UNKNOWN) continue;
    if (budget.probes >= MAX_PROBES_PER_PUZZLE || budget.exhausted) {
      return { status: 'stuck', deducedAny };
    }
    budget.probes++;
    const fillRes = trial(puzzle, x, y, FILLED, budget, null);
    if (fillRes === 'contradiction') {
      puzzle.set(x, y, EMPTY);
      deducedAny = true;
      const res = propagate(puzzle, budget, [y, height + x]);
      if (res === 'contradiction') return { status: 'contradiction', deducedAny };
      if (res === 'solved') return { status: 'solved', deducedAny: true };
      continue;
    }
    if (fillRes === 'solved') {
      trial(puzzle, x, y, FILLED, budget, puzzle);
      return { status: 'solved', deducedAny: true };
    }
    budget.probes++;
    const emptyRes = trial(puzzle, x, y, EMPTY, budget, null);
    if (emptyRes === 'contradiction') {
      puzzle.set(x, y, FILLED);
      deducedAny = true;
      const res = propagate(puzzle, budget, [y, height + x]);
      if (res === 'contradiction') return { status: 'contradiction', deducedAny };
      if (res === 'solved') return { status: 'solved', deducedAny: true };
      continue;
    }
    if (emptyRes === 'solved') {
      trial(puzzle, x, y, EMPTY, budget, puzzle);
      return { status: 'solved', deducedAny: true };
    }
    // Both values stay possible: no information from this cell.
  }
  return { status: puzzle.isSolved() ? 'solved' : 'stuck', deducedAny };
}

/**
 * Pick the branching line: among the lines with unknown cells, try the
 * most constrained first (fewest unknown cells) and take the first whose
 * consistent placements number at least 2 and at most
 * MAX_PLACEMENTS_PER_LINE. Returns { line, placements } or null when no
 * line qualifies.
 */
function pickBranchLine(puzzle) {
  const total = puzzle.height + puzzle.width;
  const candidates = [];
  for (let li = 0; li < total; li++) {
    const u = puzzle.unknownInLine(li);
    if (u > 0) candidates.push([u, li]);
  }
  candidates.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let tried = 0;
  for (const [, li] of candidates) {
    if (tried >= 12) break;
    tried++;
    const { values, n, clues } = puzzle.readLine(li);
    const placements = enumeratePlacements(values, clues, n, MAX_PLACEMENTS_PER_LINE);
    if (placements === null || placements.length < 2) continue;
    return { line: li, placements, n };
  }
  return null;
}

/**
 * Pick the branching cell: the unknown cell in the line with the fewest
 * unknown cells (rows first, then columns; ties by line index, then cell
 * index). Deterministic. Used when no line is narrow enough to branch on
 * by whole placements.
 */
function pickBranchCell(puzzle) {
  const { width, height } = puzzle;
  let bestLine = -1;
  let bestUnknown = Infinity;
  let bestIsRow = true;
  for (let y = 0; y < height; y++) {
    let u = 0;
    for (let x = 0; x < width; x++) if (puzzle.get(x, y) === UNKNOWN) u++;
    if (u > 0 && u < bestUnknown) { bestUnknown = u; bestLine = y; bestIsRow = true; }
  }
  for (let x = 0; x < width; x++) {
    let u = 0;
    for (let y = 0; y < height; y++) if (puzzle.get(x, y) === UNKNOWN) u++;
    if (u > 0 && u < bestUnknown) { bestUnknown = u; bestLine = x; bestIsRow = false; }
  }
  if (bestLine < 0) return null;
  if (bestIsRow) {
    for (let x = 0; x < width; x++) {
      if (puzzle.get(x, bestLine) === UNKNOWN) return { x, y: bestLine };
    }
  } else {
    for (let y = 0; y < height; y++) {
      if (puzzle.get(bestLine, y) === UNKNOWN) return { x: bestLine, y };
    }
  }
  return null;
}

/**
 * Depth-first search branching on whole line placements, with an explicit
 * stack. Returns true when `puzzle` holds a complete solution.
 *
 * Propagation is seeded: the root run seeds every line once, and after a
 * placement is written only the lines perpendicular to it are seeded — the
 * queue then grows from the cells that actually changed. When no line is
 * narrow enough to branch on by placements, the search falls back to
 * branching on a single cell in the most constrained line.
 */
function search(puzzle, budget) {
  // Perpendicular lines of line `li`: the lines that cross it.
  const crossOf = (li) => {
    if (li < puzzle.height) {
      const out = [];
      for (let x = 0; x < puzzle.width; x++) out.push(puzzle.height + x);
      return out;
    }
    const out = [];
    for (let y = 0; y < puzzle.height; y++) out.push(y);
    return out;
  };
  const stack = [];
  let current = puzzle;
  let seeds = null;
  for (;;) {
    if (budget.nodes >= MAX_SEARCH_NODES_PER_PUZZLE || budget.exhausted) return false;
    budget.nodes++;
    const res = propagate(current, budget, seeds);
    seeds = null;
    if (res === 'solved') {
      puzzle.copyFrom(current);
      return true;
    }
    if (res === 'contradiction') {
      // Backtrack: pop frames until one still has an untried alternative.
      let backtracked = false;
      while (stack.length > 0) {
        const frame = stack[stack.length - 1];
        if (frame.kind === 'line') {
          if (frame.next < frame.placements.length) {
            const placement = frame.placements[frame.next++];
            const next = frame.grid.clone();
            next.writePlacement(frame.line, placement, frame.n);
            current = next;
            seeds = crossOf(frame.line);
            backtracked = true;
            break;
          }
        } else if (frame.nextValue !== 0) {
          const value = frame.nextValue;
          frame.nextValue = 0;
          const next = frame.grid.clone();
          next.set(frame.x, frame.y, value);
          current = next;
          seeds = [frame.y, puzzle.height + frame.x];
          backtracked = true;
          break;
        }
        stack.pop();
      }
      if (!backtracked) return false;
      continue;
    }
    // Stuck: branch on the most constrained line's placements, or on a
    // single cell when no line is narrow enough.
    const branch = pickBranchLine(current);
    if (branch) {
      const frame = {
        kind: 'line',
        grid: current.clone(),
        line: branch.line,
        placements: branch.placements,
        n: branch.n,
        next: 1,
      };
      stack.push(frame);
      const next = current.clone();
      next.writePlacement(branch.line, branch.placements[0], branch.n);
      current = next;
      seeds = crossOf(branch.line);
    } else {
      const cell = pickBranchCell(current);
      if (!cell) return false;
      const frame = {
        kind: 'cell',
        grid: current.clone(),
        x: cell.x,
        y: cell.y,
        nextValue: EMPTY,
      };
      stack.push(frame);
      const next = current.clone();
      next.set(cell.x, cell.y, FILLED);
      current = next;
      seeds = [cell.y, puzzle.height + cell.x];
    }
  }
}

/**
 * Deterministic PRNG (mulberry32). A fixed seed makes every run identical;
 * the solver never reads the wall clock or the environment for variation.
 */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Minimum flips to make a complete line pattern satisfy its clue: the
 * true per-line distance to feasibility, and a far better search gradient
 * than comparing block lists. DP over (blocks placed, next free position)
 * with prefix sums for block costs; O(n * k).
 */
function minFlips(pattern, clues, n, scratch) {
  const k = clues.length;
  const stride = n + 1;
  const dp = scratch.dp;
  const prefE = scratch.prefE;
  const prefF = scratch.prefF;
  dp.fill(1000000, 0, (k + 1) * stride);
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < n; i++) {
    prefE[i + 1] = prefE[i] + (pattern[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (pattern[i] === FILLED ? 1 : 0);
  }
  dp[0] = 0;
  // Block outer, position inner: when cell (b, i) is processed, both of
  // its predecessors ((b, i-1) and (b-1, s) with s < i) are already final,
  // and the row offsets can be hoisted out of the inner loop.
  for (let b = 0; b <= k; b++) {
    const rowOff = b * stride;
    const nextOff = (b + 1) * stride;
    for (let i = 0; i <= n; i++) {
      const cur = dp[rowOff + i];
      if (cur >= 1000000) continue;
      // Leave cell i empty.
      if (i < n) {
        const idx = rowOff + i + 1;
        const c = cur + (pattern[i] === FILLED ? 1 : 0);
        if (c < dp[idx]) dp[idx] = c;
      }
      // Start block b at cell i.
      if (b < k) {
        const len = clues[b];
        const end = i + len;
        if (end <= n) {
          const blockCost = prefE[end] - prefE[i];
          if (b === k - 1) {
            const idx = nextOff + end;
            const c = cur + blockCost;
            if (c < dp[idx]) dp[idx] = c;
          } else if (end < n) {
            const idx = nextOff + end + 1;
            const c = cur + blockCost + (pattern[end] === FILLED ? 1 : 0);
            if (c < dp[idx]) dp[idx] = c;
          }
        }
      }
    }
  }
  return dp[k * stride + n];
}

/**
 * Simulated annealing on the full grid for puzzles where propagation and
 * backtracking stall. The cost is the sum over every row and column of
 * the minimum flips that would make that line satisfy its clue, so a
 * single cell flip is a meaningful move and the gradient points at the
 * solution. Cells propagation already forced are frozen; the rest start
 * random. Deterministic: all randomness comes from a fixed seed, the
 * temperature schedule is a function of the counted step, and the step
 * budget is counted, never timed.
 *
 * Returns true when a complete valid grid was found; `puzzle` then holds it.
 */
function anneal(puzzle, budget, seedBase) {
  const { width, height } = puzzle;
  const STEPS_PER_CYCLE = 50000;
  const CYCLES = 1;
  // A single cooling pass: reheating cycles were measured to land worse
  // than the first cool on these puzzles, and the 60 s wall for the whole
  // set caps how much annealing a big puzzle can get.
  const T_START = 1.2;
  const T_END = 0.03;
  let maxK = 0;
  let maxN = Math.max(width, height);
  for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
  const scratch = {
    dp: new Int32Array((maxK + 1) * (maxN + 1)),
    prefE: new Int32Array(maxN + 1),
    prefF: new Int32Array(maxN + 1),
  };
  // Persistent per-line patterns, updated in place on each flip, so the
  // cost functions never rebuild a line from the grid.
  const rowPats = [];
  const colPats = [];
  const rowCostOf = (y) => minFlips(rowPats[y], puzzle.rows[y], width, scratch);
  const colCostOf = (x) => minFlips(colPats[x], puzzle.cols[x], height, scratch);

  for (let cycle = 0; cycle < CYCLES; cycle++) {
    const rng = mulberry32((seedBase + cycle * 104729 + 987) >>> 0);
    const grid = new Int8Array(puzzle.grid);
    const frozen = new Uint8Array(width * height);
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) frozen[i] = 1;
    }
    for (let i = 0; i < grid.length; i++) {
      if (!frozen[i]) grid[i] = rng() < 0.5 ? FILLED : EMPTY;
    }
    const rowCost = new Int32Array(height);
    const colCost = new Int32Array(width);
    for (let y = 0; y < height; y++) {
      const pat = new Int8Array(width);
      for (let x = 0; x < width; x++) pat[x] = grid[y * width + x];
      rowPats[y] = pat;
    }
    for (let x = 0; x < width; x++) {
      const pat = new Int8Array(height);
      for (let y = 0; y < height; y++) pat[y] = grid[y * width + x];
      colPats[x] = pat;
    }
    let total = 0;
    for (let y = 0; y < height; y++) { rowCost[y] = rowCostOf(y); total += rowCost[y]; }
    for (let x = 0; x < width; x++) { colCost[x] = colCostOf(x); total += colCost[x]; }
    if (total === 0) {
      puzzle.grid.set(grid);
      puzzle.unknown = 0;
      return true;
    }
    const cool = Math.pow(T_END / T_START, 1 / STEPS_PER_CYCLE);
    let temp = T_START;
    for (let step = 0; step < STEPS_PER_CYCLE; step++) {
      budget.annealSteps = (budget.annealSteps || 0) + 1;
      if (budget.annealSteps > MAX_TOTAL_ANNEAL_STEPS) return false;
      temp *= cool;
      // Pick a random cell in a bad line.
      let x = -1;
      let y = -1;
      for (let attempt = 0; attempt < 12; attempt++) {
        if (rng() < 0.5) {
          const yy = Math.floor(rng() * height);
          if (rowCost[yy] === 0) continue;
          const xx = Math.floor(rng() * width);
          if (!frozen[yy * width + xx]) { x = xx; y = yy; break; }
        } else {
          const xx = Math.floor(rng() * width);
          if (colCost[xx] === 0) continue;
          const yy = Math.floor(rng() * height);
          if (!frozen[yy * width + xx]) { x = xx; y = yy; break; }
        }
      }
      if (x < 0) continue;
      const i = y * width + x;
      const oldRow = rowCost[y];
      const oldCol = colCost[x];
      const newVal = grid[i] === FILLED ? EMPTY : FILLED;
      grid[i] = newVal;
      rowPats[y][x] = newVal;
      colPats[x][y] = newVal;
      const newRow = rowCostOf(y);
      const newCol = colCostOf(x);
      const delta = newRow + newCol - oldRow - oldCol;
      if (delta <= 0 || rng() < Math.exp(-delta / temp)) {
        rowCost[y] = newRow;
        colCost[x] = newCol;
        total += delta;
        if (total === 0) {
          puzzle.grid.set(grid);
          puzzle.unknown = 0;
          return true;
        }
      } else {
        grid[i] = grid[i] === FILLED ? EMPTY : FILLED;
        rowPats[y][x] = grid[i];
        colPats[x][y] = grid[i];
      }
    }
  }
  return false;
}

const MAX_TOTAL_ANNEAL_STEPS = 50000;

/** Solve one puzzle; returns true when a complete valid grid was found. */
function solvePuzzle(parsed, budget, index) {
  // Per-puzzle counters reset here; totalLineSolves keeps accumulating
  // across the set so the global wall budget is shared, not per-puzzle.
  budget.lineSolves = 0;
  budget.probes = 0;
  budget.nodes = 0;
  const scratch = Puzzle.makeScratch(parsed);
  const puzzle = new Puzzle(parsed, scratch);
  let res = propagate(puzzle, budget);
  if (res === 'solved') return { puzzle, solved: true };
  if (res === 'contradiction') return { puzzle, solved: false };
  // Probing rounds until a round deduces nothing new.
  for (;;) {
    const round = probeRound(puzzle, budget);
    if (round.status === 'solved') return { puzzle, solved: true };
    if (round.status === 'contradiction') return { puzzle, solved: false };
    if (!round.deducedAny) break;
    if (budget.probes >= MAX_PROBES_PER_PUZZLE || budget.exhausted) break;
    const after = propagate(puzzle, budget);
    if (after === 'solved') return { puzzle, solved: true };
    if (after === 'contradiction') return { puzzle, solved: false };
  }
  if (puzzle.isSolved()) return { puzzle, solved: true };
  // Route by how much probing left unknown, not by size alone: a 40-50
  // puzzle can collapse to a handful of unknowns under probing (i006:
  // 1851 -> 25) and then the exact search finishes it in a blink, while
  // another of the same size stays near 2000 unknown (i005) and the exact
  // search only burns its budget there. Small puzzles always take the
  // exact search; anything else with many unknowns left takes annealing.
  const area = parsed.width * parsed.height;
  if (puzzle.unknown <= 200 || area <= 1200) {
    const ok = search(puzzle, budget);
    if (ok) return { puzzle, solved: true };
    if (area <= 1200) return { puzzle, solved: false };
  }
  if (anneal(puzzle, budget, index * 100003 + 7)) {
    return { puzzle, solved: true };
  }
  return { puzzle, solved: false };
}

function gridText(puzzle) {
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += puzzle.get(x, y) === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const budget = new Budget();
  for (let idx = 0; idx < ids.length; idx++) {
    const id = ids[idx];
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const parsed = parsePuzzle(text);
    const { puzzle } = solvePuzzle(parsed, budget, idx);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(puzzle));
  }
}

main();

