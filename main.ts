// Rubik's Cube solver: two-phase search (phase 1 into the <U,D,R2,F2,L2,B2>
// subgroup, phase 2 inside it), with all move/pruning tables generated at
// startup from a geometric cubie model. Deterministic: the search budget is a
// fixed node count, never a clock, so two runs write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------- geometric model ----------
// Faces in Kociemba order; facelets row-major as seen looking at each face.
const FACES = ['U', 'R', 'F', 'D', 'L', 'B'];
const NORM: Record<string, number[]> = {
  U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1],
  D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1],
};
function faceletPos(face: string, r: number, c: number): number[] {
  switch (face) {
    case 'U': return [c - 1, 1, r - 1];
    case 'R': return [1, 1 - r, 1 - c];
    case 'F': return [c - 1, 1 - r, 1];
    case 'D': return [c - 1, -1, 1 - r];
    case 'L': return [-1, 1 - r, c - 1];
    default: return [1 - c, 1 - r, -1]; // B
  }
}
// Clockwise quarter turn of a face, as seen looking at that face.
function rot(face: string, v: number[]): number[] {
  const [x, y, z] = v;
  switch (face) {
    case 'U': return [-z, y, x];
    case 'D': return [z, y, -x];
    case 'R': return [x, z, -y];
    case 'L': return [x, -z, y];
    case 'F': return [y, -x, z];
    default: return [-y, x, z]; // B
  }
}
const key = (p: number[], n: number[]) => p.join(',') + '|' + n.join(',');
const faceletIndex = new Map<string, number>();
FACES.forEach((f, fi) => {
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++)
    faceletIndex.set(key(faceletPos(f, r, c), NORM[f]), fi * 9 + r * 3 + c);
});

// Cubie positions in Kociemba order, with their ordered face names.
const CORNER_FACES = [
  ['U', 'R', 'F'], ['U', 'F', 'L'], ['U', 'L', 'B'], ['U', 'B', 'R'],
  ['D', 'F', 'R'], ['D', 'L', 'F'], ['D', 'B', 'L'], ['D', 'R', 'B'],
];
const EDGE_FACES = [
  ['U', 'R'], ['U', 'F'], ['U', 'L'], ['U', 'B'],
  ['D', 'R'], ['D', 'F'], ['D', 'L'], ['D', 'B'],
  ['F', 'R'], ['F', 'L'], ['B', 'L'], ['B', 'R'],
];
const posOf = (faces: string[]) =>
  [0, 1, 2].map(i => faces.reduce((s, f) => s + NORM[f][i], 0));
const cornerPos = CORNER_FACES.map(posOf);
const edgePos = EDGE_FACES.map(posOf);
const posIndex = (list: number[][]) => {
  const m = new Map<string, number>();
  list.forEach((p, i) => m.set(p.join(','), i));
  return m;
};
const cornerAt = posIndex(cornerPos);
const edgeAt = posIndex(edgePos);

// A move as cubie permutation + orientation deltas: new[i] comes from src[i].
interface CubieMove { cSrc: number[]; cDelta: number[]; eSrc: number[]; eDelta: number[] }
function basicMove(face: string): CubieMove {
  const axis = NORM[face].findIndex(v => v !== 0);
  const layer = NORM[face][axis];
  const build = (positions: number[][], facesList: string[][], at: Map<string, number>) => {
    const src = new Array(positions.length).fill(0);
    const delta = new Array(positions.length).fill(0);
    positions.forEach((p, j) => {
      if (p[axis] !== layer) { src[j] = j; return; }
      const np = rot(face, p);
      const i = at.get(np.join(','))!;
      src[i] = j;
      // The cubie's primary sticker (first face of its home position) after
      // rotation points along rot(primary normal); its index in the target
      // position's ordered faces is the orientation delta.
      const primary = rot(face, NORM[facesList[j][0]]);
      delta[i] = facesList[i].findIndex(f => NORM[f].join() === primary.join());
    });
    return { src, delta };
  };
  const c = build(cornerPos, CORNER_FACES, cornerAt);
  const e = build(edgePos, EDGE_FACES, edgeAt);
  return { cSrc: c.src, cDelta: c.delta, eSrc: e.src, eDelta: e.delta };
}
function compose(a: CubieMove, b: CubieMove): CubieMove {
  // apply a, then b
  const pick = (srcA: number[], dA: number[], srcB: number[], dB: number[], mod: number) => ({
    src: srcB.map(j => srcA[j]),
    delta: srcB.map((j, i) => (dA[j] + dB[i]) % mod),
  });
  const c = pick(a.cSrc, a.cDelta, b.cSrc, b.cDelta, 3);
  const e = pick(a.eSrc, a.eDelta, b.eSrc, b.eDelta, 2);
  return { cSrc: c.src, cDelta: c.delta, eSrc: e.src, eDelta: e.delta };
}
// 18 moves: face = m / 3 (U,R,F,D,L,B), power = m % 3 + 1.
const MOVES: CubieMove[] = [];
for (const f of FACES) {
  const q = basicMove(f);
  MOVES.push(q, compose(q, q), compose(compose(q, q), q));
}
const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U*,D*,R2,F2,L2,B2
const moveName = (m: number) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------- state extraction ----------
interface State { cp: number[]; co: number[]; ep: number[]; eo: number[] }
function parseCube(s: string): State {
  const colorAt = (p: number[], f: string) => s[faceletIndex.get(key(p, NORM[f]))!];
  const findCubie = (facesList: string[][], colors: string[]) => {
    const want = [...colors].sort().join();
    return facesList.findIndex(fl => [...fl].sort().join() === want);
  };
  const cp: number[] = [], co: number[] = [], ep: number[] = [], eo: number[] = [];
  CORNER_FACES.forEach((fl, i) => {
    const colors = fl.map(f => colorAt(cornerPos[i], f));
    cp.push(findCubie(CORNER_FACES, colors));
    co.push(colors.findIndex(c => c === 'U' || c === 'D'));
  });
  EDGE_FACES.forEach((fl, i) => {
    const colors = fl.map(f => colorAt(edgePos[i], f));
    const id = findCubie(EDGE_FACES, colors);
    ep.push(id);
    const primary = id < 8 ? ['U', 'D'] : ['F', 'B'];
    eo.push(primary.includes(colors[0]) ? 0 : 1);
  });
  return { cp, co, ep, eo };
}
function applyMove(st: State, m: CubieMove): State {
  return {
    cp: m.cSrc.map(j => st.cp[j]),
    co: m.cSrc.map((j, i) => (st.co[j] + m.cDelta[i]) % 3),
    ep: m.eSrc.map(j => st.ep[j]),
    eo: m.eSrc.map((j, i) => (st.eo[j] + m.eDelta[i]) % 2),
  };
}

// ---------- coordinates ----------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function permCoord(p: number[]): number {
  let coord = 0;
  for (let i = 0; i < p.length; i++) {
    let smaller = 0;
    for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) smaller++;
    coord += smaller * FACT[p.length - 1 - i];
  }
  return coord;
}
function permDecode(coord: number, n: number): number[] {
  const avail = Array.from({ length: n }, (_, i) => i);
  const p: number[] = [];
  for (let i = n - 1; i >= 0; i--) {
    const idx = (coord / FACT[i]) | 0;
    coord %= FACT[i];
    p.push(avail.splice(idx, 1)[0]);
  }
  return p;
}
const twistCoord = (co: number[]) => co.slice(0, 7).reduce((a, v) => a * 3 + v, 0);
function twistDecode(coord: number): number[] {
  const co = new Array(8).fill(0);
  let sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = coord % 3; sum += co[i]; coord = (coord / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
const flipCoord = (eo: number[]) => eo.slice(0, 11).reduce((a, v) => a * 2 + v, 0);
function flipDecode(coord: number): number[] {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = coord % 2; sum += eo[i]; coord = (coord / 2) | 0; }
  eo[11] = sum % 2;
  return eo;
}
// Slice coordinate: which 4 of the 12 edge positions hold slice edges.
const sliceRank = new Int16Array(4096).fill(-1);
const sliceMask: number[] = [];
for (let mask = 0; mask < 4096; mask++) {
  let bits = 0;
  for (let i = 0; i < 12; i++) if (mask & (1 << i)) bits++;
  if (bits === 4) { sliceRank[mask] = sliceMask.length; sliceMask.push(mask); }
}
const SLICE_GOAL = sliceRank[(1 << 8) | (1 << 9) | (1 << 10) | (1 << 11)];
const sliceCoord = (ep: number[]) => {
  let mask = 0;
  ep.forEach((e, i) => { if (e >= 8) mask |= 1 << i; });
  return sliceRank[mask];
};

// ---------- move tables ----------
function buildTable(size: number, moves: number[], next: (coord: number, m: CubieMove) => number) {
  const table = new Int32Array(size * moves.length);
  for (let coord = 0; coord < size; coord++)
    moves.forEach((mi, k) => { table[coord * moves.length + k] = next(coord, MOVES[mi]); });
  return table;
}
const ALL = Array.from({ length: 18 }, (_, i) => i);
const twistMove = buildTable(2187, ALL, (coord, m) => {
  const co = twistDecode(coord);
  return twistCoord(m.cSrc.map((j, i) => (co[j] + m.cDelta[i]) % 3));
});
const flipMove = buildTable(2048, ALL, (coord, m) => {
  const eo = flipDecode(coord);
  return flipCoord(m.eSrc.map((j, i) => (eo[j] + m.eDelta[i]) % 2));
});
const sliceMove = buildTable(495, ALL, (coord, m) => {
  const mask = sliceMask[coord];
  const ep = new Array(12).fill(0);
  let s = 8, u = 0;
  for (let i = 0; i < 12; i++) ep[i] = mask & (1 << i) ? s++ : u++;
  return sliceCoord(m.eSrc.map(j => ep[j]));
});
const cornerMove = buildTable(40320, PHASE2_MOVES, (coord, m) => {
  const cp = permDecode(coord, 8);
  return permCoord(m.cSrc.map(j => cp[j]));
});
const udEdgeMove = buildTable(40320, PHASE2_MOVES, (coord, m) => {
  const ep = permDecode(coord, 8);
  // In phase 2 the UD edges stay in UD positions; track where each goes.
  const full = [...ep, 8, 9, 10, 11];
  return permCoord(m.eSrc.slice(0, 8).map(j => full[j]));
});
const slicePermMove = buildTable(24, PHASE2_MOVES, (coord, m) => {
  const sp = permDecode(coord, 4).map(v => v + 8);
  const full = [0, 1, 2, 3, 4, 5, 6, 7, ...sp];
  return permCoord(m.eSrc.slice(8).map(j => full[j] - 8));
});

// ---------- pruning tables (BFS) ----------
function pruneTable(sizeA: number, sizeB: number, goalA: number, goalB: number,
                    moveA: Int32Array, moveB: Int32Array, nMoves: number) {
  const dist = new Int8Array(sizeA * sizeB).fill(-1);
  const queue = new Int32Array(sizeA * sizeB);
  let head = 0, tail = 0;
  const start = goalA * sizeB + goalB;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const d = dist[cur] + 1;
    for (let k = 0; k < nMoves; k++) {
      const nxt = moveA[a * nMoves + k] * sizeB + moveB[b * nMoves + k];
      if (dist[nxt] < 0) { dist[nxt] = d; queue[tail++] = nxt; }
    }
  }
  return dist;
}
const pruneTwistSlice = pruneTable(2187, 495, 0, SLICE_GOAL, twistMove, sliceMove, 18);
const pruneFlipSlice = pruneTable(2048, 495, 0, SLICE_GOAL, flipMove, sliceMove, 18);
const pruneTwistFlip = pruneTable(2187, 2048, 0, 0, twistMove, flipMove, 18);
const phase1H = (twist: number, flip: number, slice: number) => Math.max(
  pruneTwistSlice[twist * 495 + slice],
  pruneFlipSlice[flip * 495 + slice],
  pruneTwistFlip[twist * 2048 + flip]);
const pruneCornerSlice = pruneTable(40320, 24, 0, 0, cornerMove, slicePermMove, 10);
const pruneUdSlice = pruneTable(40320, 24, 0, 0, udEdgeMove, slicePermMove, 10);

// ---------- search ----------
const NODE_BUDGET = 2_000_000;
let nodes = 0;

function phase2Search(corner: number, ud: number, sp: number, bound: number,
                      prevFace: number, path: number[]): number[] | null {
  const h = Math.max(pruneCornerSlice[corner * 24 + sp], pruneUdSlice[ud * 24 + sp]);
  if (h === 0) return path;
  if (h > bound || nodes++ > NODE_BUDGET) return null;
  const children: [number, number, number, number, number][] = [];
  for (let k = 0; k < 10; k++) {
    const m = PHASE2_MOVES[k];
    const face = (m / 3) | 0;
    if (prevFace >= 0 && face % 3 === prevFace % 3 && face <= prevFace) continue;
    const nc = cornerMove[corner * 10 + k];
    const nu = udEdgeMove[ud * 10 + k];
    const ns = slicePermMove[sp * 10 + k];
    const nh = Math.max(pruneCornerSlice[nc * 24 + ns], pruneUdSlice[nu * 24 + ns]);
    if (nh <= bound - 1) children.push([nh, m, nc, nu, ns]);
  }
  children.sort((a, b) => a[0] - b[0]);
  for (const [, m, nc, nu, ns] of children) {
    const found = phase2Search(nc, nu, ns, bound - 1, (m / 3) | 0, [...path, m]);
    if (found) return found;
    if (nodes > NODE_BUDGET) return null;
  }
  return null;
}
function solvePhase2(st: State, maxLen: number): number[] | null {
  const corner = permCoord(st.cp);
  const ud = permCoord(st.ep.slice(0, 8));
  const sp = permCoord(st.ep.slice(8).map(v => v - 8));
  const h = Math.max(pruneCornerSlice[corner * 24 + sp], pruneUdSlice[ud * 24 + sp]);
  for (let bound = h; bound <= maxLen; bound++) {
    const found = phase2Search(corner, ud, sp, bound, -1, []);
    if (found) return found;
    if (nodes > NODE_BUDGET) return null;
  }
  return null;
}

function mergeMoves(moves: number[]): number[] {
  const out: number[] = [];
  for (const m of moves) {
    const face = (m / 3) | 0, power = (m % 3) + 1;
    if (out.length && ((out[out.length - 1] / 3) | 0) === face) {
      const prev = out.pop()!;
      const total = ((prev % 3) + 1 + power) % 4;
      if (total) out.push(face * 3 + total - 1);
    } else out.push(m);
  }
  return out;
}

function solve(st: State): number[] {
  nodes = 0;
  const twist0 = twistCoord(st.co), flip0 = flipCoord(st.eo), slice0 = sliceCoord(st.ep);
  let best: number[] | null = null;
  const h0 = phase1H(twist0, flip0, slice0);
  // Depth-first phase 1 with an exact depth; at each G1 leaf, phase 2 gets
  // whatever length budget would beat the incumbent.
  const dfs = (twist: number, flip: number, slice: number, depthLeft: number,
               prevFace: number, path: number[]) => {
    if (nodes++ > NODE_BUDGET) return;
    const h = phase1H(twist, flip, slice);
    if (h > depthLeft) return;
    if (depthLeft === 0) {
      if (h !== 0) return;
      let cur = st;
      for (const m of path) cur = applyMove(cur, MOVES[m]);
      const budget = (best ? best.length - 1 : 24) - path.length;
      if (budget < 0) return;
      const tail = solvePhase2(cur, budget);
      if (tail) {
        const total = mergeMoves([...path, ...tail]);
        if (!best || total.length < best.length) best = total;
      }
      return;
    }
    const children: [number, number, number, number, number][] = [];
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (prevFace >= 0 && face % 3 === prevFace % 3 && face <= prevFace) continue;
      const nt = twistMove[twist * 18 + m];
      const nf = flipMove[flip * 18 + m];
      const ns = sliceMove[slice * 18 + m];
      const nh = phase1H(nt, nf, ns);
      if (nh <= depthLeft - 1) children.push([nh, m, nt, nf, ns]);
    }
    children.sort((a, b) => a[0] - b[0]);
    for (const [, m, nt, nf, ns] of children) {
      dfs(nt, nf, ns, depthLeft - 1, (m / 3) | 0, [...path, m]);
      if (nodes > NODE_BUDGET) return;
    }
  };
  for (let d1 = h0; d1 <= 13; d1++) {
    if (best && d1 >= best.length) break;
    dfs(twist0, flip0, slice0, d1, -1, []);
    if (nodes > NODE_BUDGET) break;
    // A short incumbent is good enough; deeper phase 1 rarely beats it.
    if (best && best.length <= 16 && d1 >= h0 + 2) break;
  }
  return best ?? [];
}

// ---------- I/O ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const cube = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const solution = solve(parseCube(cube)).map(moveName).join(' ');
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), solution + '\n');
}
