// Nonogram solver: exact line solving to a fixed point, probing, and full
// depth-first search with propagation; a deterministic free local search
// (min-conflicts, seeded) as a stretch for puzzles the exact path cannot
// finish. Deterministic: fixed branch order, seeded PRNG, no clock, no
// randomness. Work is counted in line solves, never time.
//
// Cell values: 0 unknown, 1 filled, 2 empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// Work budget in line solves per puzzle (calibrated so the whole 10-puzzle
// set stays well under the 60s wall; see RESULTS.md).
const BUDGET = 400000;
// Scratch buffers for minFlipsLine (reused across calls; single-threaded,
// no reentrancy). Declared up here so they are initialised before the
// main loop below runs.
const _mfG = new Int32Array(48 * 80);
const _mfH = new Int32Array(48 * 80);
const _mfEmp = new Int32Array(80);
const _mfCol = new Int8Array(80);

/** Parse puzzle.txt into {width, height, rows, cols} (clue arrays). */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/** Block lengths of a line of cells (FILLED runs). */
function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

const sameArr = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

/** Whether a fully decided grid satisfies every clue. */
function verify(p, grid) {
  const W = p.width;
  const H = p.height;
  for (let y = 0; y < H; y++) {
    if (!sameArr(lineClueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!sameArr(lineClueOf(col), p.cols[x])) return false;
  }
  return true;
}

/**
 * One line solved exactly: `line` against `clue`. Writes every cell all
 * consistent arrangements agree on into `out` (UNKNOWN where they differ)
 * and answers true, or false when no arrangement fits (contradiction).
 *
 * Forward table fwd[j][i]: blocks 0..j-1 fit in [0, i). Backward table
 * bwd[j][i]: blocks j..k-1 fit in [i, L). A cell can be empty when some
 * split leaves it as a gap; it can be filled when some block placement
 * covers it with both sides fitting.
 */
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const empBefore = new Int32Array(L + 1);
  const filBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    empBefore[i + 1] = empBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filBefore[i + 1] = filBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmp = (a, b) => empBefore[b] - empBefore[a] === 0;
  const noFil = (a, b) => filBefore[b] - filBefore[a] === 0;
  const W = L + 1;
  const fwd = new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFil(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmp(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
        }
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFil(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmp(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const cover = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmp(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      cover[s]++;
      cover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). seedRow/seedCol
 * name the one dirty row/column to start from (-1/-1 = every line dirty).
 * work counts line solves against work.budget.
 * Returns 'solved' | 'stuck' | 'contradiction'.
 */
function propagate(p, grid, work, seedRow, seedCol) {
  const W = p.width;
  const H = p.height;
  const dirtyR = new Uint8Array(H);
  const dirtyC = new Uint8Array(W);
  if (seedRow < 0) {
    dirtyR.fill(1);
    dirtyC.fill(1);
  } else {
    dirtyR[seedRow] = 1;
    dirtyC[seedCol] = 1;
  }
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyR[y]) continue;
      dirtyR[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++work.n > work.budget) return 'stuck';
      if (!solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          dirtyC[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyC[x]) continue;
      dirtyC[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++work.n > work.budget) return 'stuck';
      if (!solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          dirtyR[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown
 * cell tried both ways. A value that contradicts is ruled out; cells both
 * trials agree on are set; repeats until a full pass moves nothing.
 * Returns 'solved' | 'stuck' | 'contradiction'.
 */
function probe(p, grid, work) {
  const W = p.width;
  let st = propagate(p, grid, work, -1, -1);
  if (st !== 'stuck') return st;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const stA = propagate(p, gA, work, y, x);
      if (stA === 'solved') {
        grid.set(gA);
        return 'solved';
      }
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const stB = propagate(p, gB, work, y, x);
      if (work.n > work.budget) return 'stuck';
      if (stA === 'contradiction' && stB === 'contradiction') return 'contradiction';
      if (stA === 'contradiction') {
        grid.set(gB);
        moved = true;
        continue;
      }
      if (stB === 'contradiction') {
        grid.set(gA);
        moved = true;
        continue;
      }
      let ch = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
          grid[i] = gA[i];
          ch = true;
        }
      }
      if (ch) {
        st = propagate(p, grid, work, -1, -1);
        if (st !== 'stuck') return st;
        moved = true;
      }
    }
  }
  return 'stuck';
}

/** The unknown cell to branch on: the first unknown cell of the line (row or column) with the fewest unknown cells. */
function branchCell(p, grid) {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search: propagate, then branch on the most constrained cell
 * (FILLED first, then EMPTY). Returns the solved grid, or null when the
 * tree is exhausted or the work budget runs out.
 */
function dfs(p, grid, work) {
  const st = propagate(p, grid, work, -1, -1);
  if (st === 'solved') return grid;
  if (st === 'contradiction' || work.n > work.budget) return null;
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const r = dfs(p, g, work);
    if (r) return r;
    if (work.n > work.budget) return null;
  }
  return null;
}

/** Solve one puzzle. Exact path first for every puzzle (propagate, probe,
 * DFS) with a size-adaptive budget: generous for the small/medium puzzles
 * (which DFS solves) and small for the large ones (which DFS cannot solve,
 * so fail fast and save wall clock). Large puzzles that exact cannot solve
 * get one bounded local-search attempt as a stretch. Always returns a
 * grid (partial if unsolved). */
function solvePuzzle(p) {
  const cells = p.width * p.height;
  const budget = cells <= 2500 ? BUDGET : 50000;
  const work = { n: 0, budget };
  const grid = new Int8Array(cells);
  let st = propagate(p, grid, work, -1, -1);
  if (st === 'solved') return { grid, work: work.n, method: 'propagate' };
  if (st === 'contradiction') return { grid, work: work.n, method: 'propagate' };
  st = probe(p, grid, work);
  if (st === 'solved') return { grid, work: work.n, method: 'probe' };
  if (st === 'contradiction') return { grid, work: work.n, method: 'probe' };
  const sol = dfs(p, grid, work);
  if (sol) return { grid: sol, work: work.n, method: 'dfs' };
  // Exact path exhausted. Fall back to local search (deterministic
  // restarts); this is the only route for the large puzzles, and a second
  // chance for medium ones DFS could not finish.
  const seedBase = p.width + 'x' + p.height + ':' + p.rows.map((r) => r.join(',')).join(';') + '|' + p.cols.map((c) => c.join(',')).join(';');
  // One restart: local search has never solved a puzzle DFS could not
  // (plateau ~130-290 in every test), so keep it as a cheap stretch only
  // and stay well inside the 60s wall.
  const restarts = 1;
  const lsMoves = 150000;
  for (let r = 0; r < restarts; r++) {
    const ls = localSearchFree(p, seedBase + '#' + r, lsMoves);
    if (ls) return { grid: ls, work: work.n, method: 'localsearchfree-r' + r };
  }
  return { grid, work: work.n, method: 'localsearchfree-failed' };
}

/**
 * Free local search (min-conflicts) with iterated local search: any single
 * cell may flip, and the energy is the sum over rows AND columns of the
 * min-flips distance to the target clue. The temperature decays with
 * stagnation and resets on improvement; when no improvement comes for
 * STALL moves, the best grid is restored and kicked (a few random flips)
 * to escape the local minimum. All randomness from a seeded PRNG
 * (deterministic). Returns a solved grid, or null when out of moves.
 */
function localSearchFree(p, seedStr, maxMoves) {
  const W = p.width;
  const H = p.height;
  const rng = mulberry32(hashSeed(seedStr));
  const grid = new Int8Array(W * H);
  for (let y = 0; y < H; y++) grid.set(randomRowPattern(p.rows[y], W, rng), y * W);
  const rowE = new Int32Array(H);
  const colE = new Int32Array(W);
  const recomputeAll = () => {
    let t = 0;
    for (let y = 0; y < H; y++) {
      rowE[y] = rowMinFlips(grid, W, y, p.rows[y]);
      t += rowE[y];
    }
    for (let x = 0; x < W; x++) {
      colE[x] = colMinFlips(grid, W, H, x, p.cols[x]);
      t += colE[x];
    }
    return t;
  };
  let total = recomputeAll();
  if (total === 0) return grid;
  const bestGrid = grid.slice();
  let bestTotal = total;
  const T0 = 2.0;
  const T1 = 0.05;
  const STALL = 40000;
  const KICK = 12;
  let sinceImprove = 0;
  let sinceKick = 0;
  for (let m = 0; m < maxMoves; m++) {
    if (total === 0) return grid;
    if (process.env.NONO_DEBUG && m % 50000 === 0) console.error('  lsf move', m, 'total', total, 'best', bestTotal);
    if (sinceImprove >= STALL) {
      grid.set(bestGrid);
      total = recomputeAll();
      for (let k = 0; k < KICK; k++) {
        const y = (rng() * H) | 0;
        const x = (rng() * W) | 0;
        grid[y * W + x] = grid[y * W + x] === FILLED ? EMPTY : FILLED;
      }
      total = recomputeAll();
      sinceImprove = 0;
      sinceKick = 0;
      if (total === 0) return grid;
      continue;
    }
    const T = T0 * Math.pow(T1 / T0, Math.min(sinceKick, STALL) / STALL);
    sinceKick++;
    let isCol;
    let idx = -1;
    if (rng() < 0.5) {
      for (let t = 0; t < 25; t++) {
        const cx = (rng() * W) | 0;
        if (colE[cx] > 0) {
          idx = cx;
          break;
        }
      }
      if (idx < 0) continue;
      isCol = true;
    } else {
      for (let t = 0; t < 25; t++) {
        const cy = (rng() * H) | 0;
        if (rowE[cy] > 0) {
          idx = cy;
          break;
        }
      }
      if (idx < 0) continue;
      isCol = false;
    }
    let y;
    let x;
    if (isCol) {
      x = idx;
      y = (rng() * H) | 0;
    } else {
      y = idx;
      x = (rng() * W) | 0;
    }
    const oldRowE = rowE[y];
    const oldColE = colE[x];
    grid[y * W + x] = grid[y * W + x] === FILLED ? EMPTY : FILLED;
    const newRowE = rowMinFlips(grid, W, y, p.rows[y]);
    const newColE = colMinFlips(grid, W, H, x, p.cols[x]);
    const delta = newRowE + newColE - oldRowE - oldColE;
    if (delta <= 0 || rng() < Math.exp(-delta / T)) {
      rowE[y] = newRowE;
      colE[x] = newColE;
      total += delta;
      if (total < bestTotal) {
        bestTotal = total;
        bestGrid.set(grid);
        sinceImprove = 0;
      } else {
        sinceImprove++;
      }
    } else {
      grid[y * W + x] = grid[y * W + x] === FILLED ? EMPTY : FILLED;
      sinceImprove++;
    }
  }
  return bestTotal === 0 ? bestGrid : null;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid, method } = solvePuzzle(puzzle);
  if (process.env.NONO_DEBUG) console.error(id, method);
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let s = '';
    for (let x = 0; x < puzzle.width; x++) s += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}

// ---------- deterministic PRNG (mulberry32) + seed hash ----------
function hashSeed(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Minimum cell flips to make `line` (FILLED/EMPTY cells) match `clue`.
// DP over positions and blocks: G[j][i] = j blocks in [0,i) ending in a
// gap, H[j][i] = j blocks in [0,i) with block j-1 ending exactly at i-1.
// Zero exactly when the line satisfies its clue. Scratch buffers are
// reused across calls (single-threaded, no reentrancy).
function minFlipsLine(line, clue) {
  const L = line.length;
  const k = clue.length;
  const INF = 1e9;
  const Wd = L + 1;
  const G = _mfG;
  const Hh = _mfH;
  const empPref = _mfEmp;
  const size = (k + 1) * Wd;
  G.fill(INF, 0, size);
  Hh.fill(INF, 0, size);
  empPref[0] = 0;
  for (let i = 0; i < L; i++) empPref[i + 1] = empPref[i] + (line[i] === EMPTY ? 1 : 0);
  G[0] = 0;
  for (let i = 0; i < L; i++) {
    const cellFilled = line[i] === FILLED;
    for (let j = 0; j <= k; j++) {
      const g = G[j * Wd + i];
      if (g < INF) {
        const cg = g + (cellFilled ? 1 : 0);
        if (cg < G[j * Wd + i + 1]) G[j * Wd + i + 1] = cg;
        if (j < k) {
          const len = clue[j];
          const e = i + len;
          if (e <= L) {
            const cb = g + (empPref[e] - empPref[i]);
            if (cb < Hh[(j + 1) * Wd + e]) Hh[(j + 1) * Wd + e] = cb;
          }
        }
      }
      const h = Hh[j * Wd + i];
      if (h < INF) {
        const cg = h + (cellFilled ? 1 : 0);
        if (cg < G[j * Wd + i + 1]) G[j * Wd + i + 1] = cg;
      }
    }
  }
  const ans = Math.min(G[k * Wd + L], Hh[k * Wd + L]);
  return ans >= INF ? INF : ans;
}

// Minimum flips for one row / one column of the grid.
function rowMinFlips(grid, W, y, clue) {
  return minFlipsLine(grid.subarray(y * W, (y + 1) * W), clue);
}
function colMinFlips(grid, W, H, x, clue) {
  for (let y = 0; y < H; y++) _mfCol[y] = grid[y * W + x];
  return minFlipsLine(_mfCol.subarray(0, H), clue);
}

// ---------- row blocks and block shifts (row clue preserving) ----------
function rowBlocksOf(grid, W, y) {
  const blocks = [];
  let x = 0;
  while (x < W) {
    if (grid[y * W + x] === FILLED) {
      const s = x;
      while (x < W && grid[y * W + x] === FILLED) x++;
      blocks.push([s, x - s]);
    } else x++;
  }
  return blocks;
}
// Whether block bi of row y can shift by dir (-1 left, +1 right) without
// changing the row's block structure. Returns the two changed columns, or null.
function shiftLegal(grid, W, y, blocks, bi, dir) {
  const [s, len] = blocks[bi];
  if (dir < 0) {
    if (s === 0) return null;
    if (grid[y * W + s - 1] !== EMPTY) return null;
    if (s - 1 > 0 && grid[y * W + s - 2] === FILLED) return null;
    return [s - 1, s + len - 1];
  }
  const e = s + len;
  if (e >= W) return null;
  if (grid[y * W + e] !== EMPTY) return null;
  if (e + 1 < W && grid[y * W + e + 1] === FILLED) return null;
  return [s, e];
}

// A uniformly random valid arrangement of a row's blocks (stars and bars
// over the free slack), using rng. Deterministic for a fixed rng.
function randomRowPattern(clue, W, rng) {
  const row = new Int8Array(W).fill(EMPTY);
  const k = clue.length;
  if (k === 0) return row;
  const totalLen = clue.reduce((s, v) => s + v, 0);
  const slack = W - totalLen - (k - 1);
  const cuts = new Set();
  while (cuts.size < k) cuts.add((rng() * (slack + k)) | 0);
  const bars = [...cuts].sort((a, b) => a - b);
  const h = [];
  let prev = -1;
  for (let i = 0; i < k; i++) {
    h.push(bars[i] - prev - 1);
    prev = bars[i];
  }
  h.push(slack + k - 1 - prev);
  let x = h[0];
  for (let j = 0; j < k; j++) {
    for (let t = 0; t < clue[j]; t++) row[x + t] = FILLED;
    x += clue[j];
    if (j < k - 1) x += h[j + 1] + 1;
  }
  return row;
}

/**
 * Local search for puzzles line solving cannot crack: every row always
 * satisfies its clue exactly (moves are single-cell block shifts), and the
 * energy is the sum over columns of the block edit distance to the target
 * clue. Simulated annealing with a fixed schedule, focused on violated
 * columns, all randomness from a seeded PRNG (deterministic).
 * Returns a solved grid, or null when the move budget runs out.
 */
function localSearch(p, seedStr, maxMoves) {
  const W = p.width;
  const H = p.height;
  const rng = mulberry32(hashSeed(seedStr));
  const grid = new Int8Array(W * H);
  for (let y = 0; y < H; y++) {
    grid.set(randomRowPattern(p.rows[y], W, rng), y * W);
  }
  const colE = new Int32Array(W);
  let total = 0;
  for (let x = 0; x < W; x++) {
    colE[x] = colMinFlips(grid, W, H, x, p.cols[x]);
    total += colE[x];
  }
  if (total === 0) return grid;
  const T0 = 2.0;
  const T1 = 0.01;
  for (let m = 0; m < maxMoves; m++) {
    if (total === 0) return grid;
    if (process.env.NONO_DEBUG && m % 50000 === 0) console.error('  ls move', m, 'total', total, 'T', T0 * Math.pow(T1 / T0, m / maxMoves));
    const T = T0 * Math.pow(T1 / T0, m / maxMoves);
    // A violated column to focus on (random trial; most columns are bad early).
    let bx = -1;
    for (let t = 0; t < 25; t++) {
      const cx = (rng() * W) | 0;
      if (colE[cx] > 0) {
        bx = cx;
        break;
      }
    }
    const y = (rng() * H) | 0;
    const blocks = rowBlocksOf(grid, W, y);
    if (blocks.length === 0) continue;
    const cands = [];
    for (let b = 0; b < blocks.length; b++) {
      for (const d of [-1, 1]) {
        const c = shiftLegal(grid, W, y, blocks, b, d);
        if (c) cands.push({ bi: b, dir: d, cols: c });
      }
    }
    if (cands.length === 0) continue;
    let pool = cands;
    if (bx >= 0) {
      const focused = cands.filter((c) => c.cols[0] === bx || c.cols[1] === bx);
      if (focused.length > 0) pool = focused;
    }
    const pick = pool[(rng() * pool.length) | 0];
    const [s, len] = blocks[pick.bi];
    const [c1, c2] = pick.cols;
    const oldE = colE[c1] + colE[c2];
    if (pick.dir < 0) {
      grid[y * W + (s - 1)] = FILLED;
      grid[y * W + (s + len - 1)] = EMPTY;
    } else {
      grid[y * W + s] = EMPTY;
      grid[y * W + (s + len)] = FILLED;
    }
    const newE1 = colMinFlips(grid, W, H, c1, p.cols[c1]);
    const newE2 = colMinFlips(grid, W, H, c2, p.cols[c2]);
    const delta = newE1 + newE2 - oldE;
    if (delta <= 0 || rng() < Math.exp(-delta / T)) {
      colE[c1] = newE1;
      colE[c2] = newE2;
      total += delta;
    } else {
      if (pick.dir < 0) {
        grid[y * W + (s - 1)] = EMPTY;
        grid[y * W + (s + len - 1)] = FILLED;
      } else {
        grid[y * W + s] = FILLED;
        grid[y * W + (s + len)] = EMPTY;
      }
    }
  }
  return total === 0 ? grid : null;
}
