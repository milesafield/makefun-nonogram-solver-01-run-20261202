// Nonogram solver — my own implementation, written from scratch.
// Strategy: exact line solving (forward/backward placement DP) to a fixed
// point, then full probing (try every unknown cell both ways; a value that
// contradicts is ruled out), then depth-first search with propagation at
// every node. Deterministic: no wall clock, no randomness; all budgets are
// counted in work (line solves and search nodes), so two runs agree.
//
// Propagation is seeded: after the first full pass, only the lines a change
// touches are re-solved, so a probe or a branch costs a small cascade
// instead of a whole pass.
//
// Input:  /input/<id>/puzzle.txt — "<width> <height>", then one line of
//         block lengths per row (top to bottom), then one per column
//         (left to right); an empty line's clue is "0".
// Output: /output/<id>/solution.txt — one line per row, '#' filled,
//         '.' empty, exactly width cells per row.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/** A line's block lengths, as the checker computes them from a solved line. */
function clueOf(cells: boolean[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** True when the grid satisfies every row and column clue. */
function verify(grid: Int8Array, p: Puzzle): boolean {
  const W = p.width;
  const H = p.height;
  for (let y = 0; y < H; y++) {
    const row: boolean[] = [];
    for (let x = 0; x < W; x++) row.push(grid[y * W + x] === FILLED);
    if (!sameClue(clueOf(row), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col: boolean[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x] === FILLED);
    if (!sameClue(clueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

/**
 * One exact line solve. `line` holds UNKNOWN/FILLED/EMPTY, `clue` its block
 * lengths. Writes every cell forced by all consistent placements into `out`
 * (0 = still unknown) and answers true, or false on contradiction.
 *
 * Forward table fwd[j][i]: blocks 0..j-1 fit in line[0..i) ending cleanly
 * (no FILLED after the last block inside the prefix). Backward table
 * bwd[j][i]: blocks j..k-1 fit in line[i..L) starting cleanly. A cell can
 * be empty when some split of the blocks fits around it; it can be filled
 * when some block covers it with fitting blocks on both sides.
 */
class LineSolver {
  private fwd: Int8Array;
  private bwd: Int8Array;
  private emptyPref: Int32Array;
  private filledPref: Int32Array;
  private canFill: Uint8Array;
  private canEmpty: Uint8Array;

  constructor(maxLen: number, maxBlocks: number) {
    const n = (maxBlocks + 1) * (maxLen + 1);
    this.fwd = new Int8Array(n);
    this.bwd = new Int8Array(n);
    this.emptyPref = new Int32Array(maxLen + 1);
    this.filledPref = new Int32Array(maxLen + 1);
    this.canFill = new Uint8Array(maxLen);
    this.canEmpty = new Uint8Array(maxLen);
  }

  solve(line: Int8Array, clue: Clue, out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i]! + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyPref[b]! - emptyPref[a]! === 0;
    const noFilled = (a: number, b: number): boolean => filledPref[b]! - filledPref[a]! === 0;

    // Forward: fwd[j][i] for j = 0..k, i = 0..L.
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        if (!ok && i >= len && noEmpty(i - len, i)) {
          if (i - len === 0) {
            if (fwd[prev]) ok = 1;
          } else if (line[i - len - 1] !== FILLED && fwd[prev + i - len - 1]) {
            ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W1 + L]) return false;

    // Backward: bwd[j][i] for j = k..0, i = L..0.
    const kb = k * W1;
    for (let i = 0; i <= L; i++) bwd[kb + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W1;
      const next = (j + 1) * W1;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        if (!ok && i + len <= L && noEmpty(i, i + len)) {
          if (i + len === L) {
            if (bwd[next + L]) ok = 1;
          } else if (line[i + len] !== FILLED && bwd[next + i + len + 1]) {
            ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    if (!bwd[0]) return false;

    // Can each cell be empty? Split blocks j before / j after around it.
    this.canEmpty.fill(0, 0, L);
    for (let j = 0; j <= k; j++) {
      const fb = j * W1;
      const bb = j * W1;
      for (let i = 0; i < L; i++) {
        if (fwd[fb + i] && bwd[bb + i + 1]) this.canEmpty[i] = 1;
      }
    }
    // Can each cell be filled? Some block covering it, with fitting blocks
    // on both sides (and empty separators where the block does not touch
    // the line's edge).
    this.canFill.fill(0, 0, L);
    for (let b = 0; b < k; b++) {
      const len = clue[b]!;
      const fb = b * W1;
      const bb = (b + 1) * W1;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        if (s === 0 ? !fwd[fb] : line[s - 1] === FILLED || !fwd[fb + s - 1]) continue;
        const e = s + len;
        if (e === L ? !bwd[bb + L] : line[e] === FILLED || !bwd[bb + e + 1]) continue;
        for (let i = s; i < e; i++) this.canFill[i] = 1;
      }
    }

    for (let i = 0; i < L; i++) {
      const cf = this.canFill[i] === 1;
      const ce = this.canEmpty[i] === 1;
      if (!cf && !ce) return false;
      if (line[i] === FILLED && !cf) return false;
      if (line[i] === EMPTY && !ce) return false;
      out[i] = cf && !ce ? FILLED : !cf && ce ? EMPTY : UNKNOWN;
    }
    return true;
  }
}

interface Ctx {
  lineSolves: number;
  lineBudget: number;
  nodes: number;
  nodeBudget: number;
  probeOk: boolean;
}

/** Solver state for one puzzle: grid plus propagation machinery. */
class Solver {
  private p: Puzzle;
  private W: number;
  private H: number;
  private ls: LineSolver;
  private lineBuf: Int8Array;
  private outBuf: Int8Array;
  private queue: number[];
  private inQueue: Uint8Array;
  private rowUnknown: Int32Array;
  private colUnknown: Int32Array;

  constructor(p: Puzzle) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    let maxBlocks = 0;
    for (const c of p.rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of p.cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.ls = new LineSolver(Math.max(p.width, p.height), maxBlocks);
    this.lineBuf = new Int8Array(Math.max(p.width, p.height));
    this.outBuf = new Int8Array(Math.max(p.width, p.height));
    this.queue = [];
    this.inQueue = new Uint8Array(p.height + p.width);
    this.rowUnknown = new Int32Array(p.height);
    this.colUnknown = new Int32Array(p.width);
  }

  private setCell(grid: Int8Array, x: number, y: number, v: number): void {
    const i = y * this.W + x;
    if (grid[i] === v) return;
    if (grid[i] === UNKNOWN) {
      this.rowUnknown[y]!--;
      this.colUnknown[x]!--;
    }
    grid[i] = v;
    this.enqueue(y);
    this.enqueue(this.H + x);
  }

  private enqueue(line: number): void {
    if (!this.inQueue[line]) {
      this.inQueue[line] = 1;
      this.queue.push(line);
    }
  }

  private resetQueue(): void {
    this.queue.length = 0;
    this.inQueue.fill(0);
  }

  private seedAll(): void {
    this.resetQueue();
    for (let l = 0; l < this.H + this.W; l++) this.enqueue(l);
  }

  private seedCell(x: number, y: number): void {
    this.resetQueue();
    this.enqueue(y);
    this.enqueue(this.H + x);
  }

  /** Solve one line of the grid, writing forced cells back. False = contradiction. */
  private solveGridLine(grid: Int8Array, line: number, ctx: Ctx): boolean {
    ctx.lineSolves++;
    if (ctx.lineSolves > ctx.lineBudget) return false;
    const W = this.W;
    const H = this.H;
    if (line < H) {
      const y = line;
      const row = grid.subarray(y * W, (y + 1) * W);
      if (!this.ls.solve(row, this.p.rows[y]!, this.outBuf)) return false;
      for (let x = 0; x < W; x++) {
        const v = this.outBuf[x]!;
        if (v !== UNKNOWN && row[x] === UNKNOWN) this.setCell(grid, x, y, v);
      }
    } else {
      const x = line - H;
      for (let y = 0; y < H; y++) this.lineBuf[y] = grid[y * W + x]!;
      if (!this.ls.solve(this.lineBuf.subarray(0, H), this.p.cols[x]!, this.outBuf)) return false;
      for (let y = 0; y < H; y++) {
        const v = this.outBuf[y]!;
        if (v !== UNKNOWN && grid[y * W + x] === UNKNOWN) this.setCell(grid, x, y, v);
      }
    }
    return true;
  }

  /**
   * Process the queued lines to a fixed point. The caller seeds the queue
   * first (seedAll, or seedCell for a single changed cell). Returns
   * 'solved' | 'stuck' | 'contradiction' | 'budget'.
   */
  propagate(grid: Int8Array, ctx: Ctx): string {
    let head = 0;
    while (head < this.queue.length) {
      const line = this.queue[head++]!;
      this.inQueue[line] = 0;
      if (!this.solveGridLine(grid, line, ctx)) {
        this.queue.length = 0;
        this.inQueue.fill(0);
        return ctx.lineSolves > ctx.lineBudget ? 'budget' : 'contradiction';
      }
    }
    this.queue.length = 0;
    this.inQueue.fill(0);
    return this.unknownCount() === 0 ? 'solved' : 'stuck';
  }

  private unknownCount(): number {
    let n = 0;
    for (let y = 0; y < this.H; y++) n += this.rowUnknown[y]!;
    return n;
  }

  /** Reset the unknown counters from a grid (used after copying). */
  private recount(grid: Int8Array): void {
    this.rowUnknown.fill(0);
    this.colUnknown.fill(0);
    for (let y = 0; y < this.H; y++) {
      for (let x = 0; x < this.W; x++) {
        if (grid[y * this.W + x] === UNKNOWN) {
          this.rowUnknown[y]!++;
          this.colUnknown[x]!++;
        }
      }
    }
  }

  /**
   * One probing round: every unknown cell is tried both ways on a copy,
   * seeded from that cell alone. A trial that contradicts rules its value
   * out — and the surviving trial's whole grid (every cell its propagation
   * settled) is taken over, not just the probed cell. When neither trial
   * contradicts, the cells both trials agree on are taken over. Returns
   * {fixed, lines, solved}: the cells fixed, the lines they touch (for
   * re-propagation), and whether a trial solved the puzzle outright.
   * {fixed: -1} when the work budget ran out (nothing copied on budget).
   */
  probeRound(grid: Int8Array, ctx: Ctx): { fixed: number; lines: number[]; solved: boolean } {
    let fixed = 0;
    let solved = false;
    const lines: number[] = [];
    const seen = new Uint8Array(this.H + this.W);
    const touch = (x: number, y: number): void => {
      if (!seen[y]) {
        seen[y] = 1;
        lines.push(y);
      }
      if (!seen[this.H + x]) {
        seen[this.H + x] = 1;
        lines.push(this.H + x);
      }
    };
    // Copy a trial grid over the real one, counting the newly fixed cells
    // and the lines they touch. Only called when the trial is proven valid.
    const takeOver = (trial: Int8Array): void => {
      for (let y = 0; y < this.H; y++) {
        for (let x = 0; x < this.W; x++) {
          const i = y * this.W + x;
          if (grid[i] === UNKNOWN && trial[i] !== UNKNOWN) {
            grid[i] = trial[i];
            this.rowUnknown[y]!--;
            this.colUnknown[x]!--;
            touch(x, y);
            fixed++;
          }
        }
      }
    };
    const W = this.W;
    const H = this.H;
    const copyA = new Int8Array(W * H);
    const copyB = new Int8Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        if (ctx.lineSolves > ctx.lineBudget) return { fixed: -1, lines, solved };
        const savedRow = this.rowUnknown.slice();
        const savedCol = this.colUnknown.slice();
        // Trial A: cell FILLED, seeded from this cell alone.
        copyA.set(grid);
        this.recount(copyA);
        this.setCell(copyA, x, y, FILLED);
        const ra = this.propagate(copyA, ctx);
        // Trial B: cell EMPTY, seeded from this cell alone.
        copyB.set(grid);
        this.rowUnknown.set(savedRow);
        this.colUnknown.set(savedCol);
        this.recount(copyB);
        this.setCell(copyB, x, y, EMPTY);
        const rb = this.propagate(copyB, ctx);
        // Restore the real grid's counters (the trials used their own).
        this.rowUnknown.set(savedRow);
        this.colUnknown.set(savedCol);
        if (ra === 'budget' || rb === 'budget') return { fixed: -1, lines, solved };
        if (ra === 'solved') {
          grid.set(copyA);
          this.recount(grid);
          return { fixed: fixed + 1, lines, solved: true };
        }
        if (rb === 'solved') {
          grid.set(copyB);
          this.recount(grid);
          return { fixed: fixed + 1, lines, solved: true };
        }
        if (ra === 'contradiction' && rb === 'contradiction') return { fixed: -2, lines, solved };
        if (ra === 'contradiction') {
          takeOver(copyB);
          solved = false;
        } else if (rb === 'contradiction') {
          takeOver(copyA);
          solved = false;
        } else {
          // Neither contradicts: take the consensus cells.
          for (let i = 0; i < W * H; i++) {
            if (grid[i] === UNKNOWN && copyA[i] !== UNKNOWN && copyA[i] === copyB[i]) {
              grid[i] = copyA[i];
              this.rowUnknown[(i / W) | 0]!--;
              this.colUnknown[i % W]!--;
              touch(i % W, (i / W) | 0);
              fixed++;
            }
          }
        }
        if (ctx.lineSolves > ctx.lineBudget) return { fixed: -1, lines, solved };
      }
    }
    return { fixed, lines, solved };
  }

  /** Pick a branching cell: first unknown cell of the most constrained line. */
  private pickCell(grid: Int8Array): [number, number] | null {
    let bestLine = -1;
    let bestN = Infinity;
    for (let y = 0; y < this.H; y++) {
      const n = this.rowUnknown[y]!;
      if (n > 0 && n < bestN) {
        bestN = n;
        bestLine = y;
      }
    }
    for (let x = 0; x < this.W; x++) {
      const n = this.colUnknown[x]!;
      if (n > 0 && n < bestN) {
        bestN = n;
        bestLine = this.H + x;
      }
    }
    if (bestLine < 0) return null;
    if (bestLine < this.H) {
      const y = bestLine;
      for (let x = 0; x < this.W; x++) {
        if (grid[y * this.W + x] === UNKNOWN) return [x, y];
      }
    } else {
      const x = bestLine - this.H;
      for (let y = 0; y < this.H; y++) {
        if (grid[y * this.W + x] === UNKNOWN) return [x, y];
      }
    }
    return null;
  }

  /** Depth-first search with propagation at every node. Queue is pre-seeded by the caller. */
  private dfs(grid: Int8Array, ctx: Ctx, depth: number): Int8Array | null {
    ctx.nodes++;
    if (ctx.nodes > ctx.nodeBudget) return null;
    const r = this.propagate(grid, ctx);
    if (r === 'solved') return grid;
    if (r !== 'stuck') return null;
    // Probe at shallow depth: it prunes the tree hard and is cheap there.
    // (Only when the root probing was productive — see solve(): a
    // probe-resistant puzzle wastes its budget here instead of branching.)
    if (depth <= 1 && ctx.lineSolves <= ctx.lineBudget && ctx.probeOk) {
      const pr = this.probeRound(grid, ctx);
      if (pr.solved) return grid;
      if (pr.fixed === -2) return null;
      if (pr.fixed > 0) {
        this.resetQueue();
        for (const l of pr.lines) this.enqueue(l);
        return this.dfs(grid, ctx, depth);
      }
      if (pr.fixed === -1) return null;
    }
    const cell = this.pickCell(grid);
    if (!cell) return null;
    const [x, y] = cell;
    const savedRow = this.rowUnknown.slice();
    const savedCol = this.colUnknown.slice();
    for (const v of [FILLED, EMPTY]) {
      const copy = new Int8Array(grid);
      copy[y * this.W + x] = v;
      this.recount(copy);
      this.seedCell(x, y);
      const hit = this.dfs(copy, ctx, depth + 1);
      if (hit) return hit;
      this.rowUnknown.set(savedRow);
      this.colUnknown.set(savedCol);
      if (ctx.nodes > ctx.nodeBudget || ctx.lineSolves > ctx.lineBudget) return null;
    }
    return null;
  }

  /** Solve one puzzle; always returns a grid (a solution, or the best partial). */
  solve(ctx: Ctx): Int8Array {
    const grid = new Int8Array(this.W * this.H);
    this.recount(grid);
    this.seedAll();
    let r = this.propagate(grid, ctx);
    if (process.env.NONO_DEBUG) console.error(`  init propagate: ${r} unknowns=${this.unknownCount()} lineSolves=${ctx.lineSolves}`);
    if (r === 'solved') return grid;
    // Probe rounds until nothing moves. A round that fixes almost nothing
    // means probing is not productive on this puzzle: stop and let the
    // search have the remaining budget instead of burning it on probes.
    for (let round = 0; round < 8 && r === 'stuck'; round++) {
      const pr = this.probeRound(grid, ctx);
      if (process.env.NONO_DEBUG) console.error(`  probe round ${round}: fixed=${pr.fixed} solved=${pr.solved} unknowns=${this.unknownCount()} lineSolves=${ctx.lineSolves}`);
      if (pr.solved) return grid;
      if (pr.fixed <= 0) {
        ctx.probeOk = false;
        break;
      }
      if (pr.fixed < 20) {
        ctx.probeOk = false;
        break;
      }
      this.resetQueue();
      for (const l of pr.lines) this.enqueue(l);
      r = this.propagate(grid, ctx);
      if (r === 'solved') return grid;
      if (r !== 'stuck') break;
    }
    if (r === 'stuck') {
      this.seedAll();
      const hit = this.dfs(grid, ctx, 0);
      if (hit && verify(hit, this.p)) return hit;
    }
    // Fallback: the propagated partial grid, unknowns as empty.
    return grid;
  }
}

function gridText(grid: Int8Array, p: Puzzle): string {
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  // Work budgets per instance (counted, never the clock): line solves and
  // search nodes. Sized by puzzle area so the whole set stays far inside
  // the 60 s wall — the small and mid puzzles solve far below these caps,
  // and the big ones fail fast instead of eating the wall.
  const area = puzzle.width * puzzle.height;
  const ctx: Ctx =
    area <= 1200
      ? { lineSolves: 0, lineBudget: 30000, nodes: 0, nodeBudget: 5000, probeOk: true }
      : area <= 2600
        ? { lineSolves: 0, lineBudget: 180000, nodes: 0, nodeBudget: 20000, probeOk: true }
        : { lineSolves: 0, lineBudget: 80000, nodes: 0, nodeBudget: 5000, probeOk: true };
  const grid = solver.solve(ctx);
  if (process.env.NONO_DEBUG) {
    console.error(`${id}: ${puzzle.width}x${puzzle.height} lineSolves=${ctx.lineSolves} nodes=${ctx.nodes} verified=${verify(grid, puzzle)}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(grid, puzzle));
}
