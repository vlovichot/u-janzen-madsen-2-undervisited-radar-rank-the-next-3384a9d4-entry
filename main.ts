// Undervisited Radar: rank the games most likely to pass 100,000 visits in 30 days.
//
// Model (refitted on the kit's 12 practice snapshots):
//  - Each game gets a robust log-linear (Theil-Sen) fit of its 14 daily visits.
//    A 30-day geometric projection of the fitted level gives a
//    projected-visits / visits-needed ratio; one-day spikes are down-weighted
//    because the median-based fit ignores them.
//  - Two L2-regularized logistic regression models turn features into a
//    breakout probability: one for established games (5+ days of history),
//    one for new launches (<=4 days), where the launch model keys on the
//    multiple of current level the game still needs, plus favorites share
//    and session length ("staying power"). The grower model also uses
//    shareLast3: the share of total visits arriving in the last 3 nonzero
//    days, capturing how much of a game's traffic is recent momentum.
//  - A week-level gate detects no-breakout weeks (the whole platform's
//    growth distribution shifts down) and answers with an empty list.
//  - Otherwise the list length (0..10) is chosen by Monte Carlo to maximise
//    the probability of clearing the checker's pass bar under the fitted
//    probabilities (fixed seed, so the output is deterministic).
//  - Round 2 changes: the weights were refitted on the 12 practice
//    snapshots with L2-regularized logistic regression, the grower model
//    gained the shareLast3 feature, and the list length is now chosen to
//    maximise the probability of clearing the 0.4 pass bar.
//
// Reads /input/<id>.in (or $MAKEFUN_INPUT_DIR, or argv[2]) and writes
// {"ranked": [...]} to /output/<id>.out (or $MAKEFUN_OUTPUT_DIR, or argv[3]).
// Node 22, stdlib only.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';

// ---- fitted weights (logistic regression on the 12 practice snapshots) ----
const GROWER = {
  mu: [-2.934667, 4.450045, 0.014328, 0.019918, 0.052541, 2.466688, 4.002998, 0.227294, 1.087341, 1.238275, 11.439534, 0.460963, 0.741211, 0.261971, 0.052153, 0.144312],
  sd: [1.764255, 1.515907, 0.058771, 0.07823, 0.029636, 0.618286, 1.236611, 0.423201, 0.161447, 0.213412, 0.073314, 0.148715, 0.865807, 0.255436, 0.386176, 0.155542],
  w: [0.791217, 0.621456, 0.272545, 0.283634, 0.341409, 0.361885, 0.085215, -0.162842, 0.102063, 0.158981, -0.22668, 0.103011, -0.172868, -0.252352, -0.277686, -0.018127],
  b0: -5.56779,
};
const LAUNCH = {
  mu: [2.260005, 5.836837, 0.05196, 2.413311, 1.243531, 1.074147, 0.011333],
  sd: [1.053536, 1.040256, 0.03125, 0.630357, 0.313941, 0.155152, 0.31002],
  w: [-0.193916, 0.196982, 0.166392, 0.186738, -0.10993, 0.230314, 0.236401],
  b0: -2.979464,
};
const P_SCALE = 1;

// ---- helpers ----
function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}
function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}
function theilSen(xs: number[], ys: number[]): [number, number] {
  const slopes: number[] = [];
  for (let i = 0; i < xs.length; i++) {
    for (let j = i + 1; j < xs.length; j++) {
      slopes.push((ys[j] - ys[i]) / (xs[j] - xs[i]));
    }
  }
  const b = slopes.length ? median(slopes) : 0;
  const a = median(ys.map((y, i) => y - b * xs[i]));
  return [a, b];
}
function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-clamp(z, -30, 30)));
}
function logitProb(model: { mu: number[]; sd: number[]; w: number[]; b0: number }, x: number[]): number {
  let z = model.b0;
  for (let i = 0; i < x.length; i++) z += model.w[i] * ((x[i] - model.mu[i]) / model.sd[i]);
  return Math.min(0.99, sigmoid(z) * P_SCALE);
}
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const W = (i: number): number => 1 / Math.log2(i + 1);
const WARR: number[] = Array.from({ length: 21 }, (_, i) => W(i + 1));

// ---- input / output discovery ----
// The grader mounts one case at /input/<id>.in and reads /output/<id>.out;
// the process driver instead names those directories through
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR. Explicit argv paths win.
function scanDir(dir: string): { path: string; id: string } | null {
  try {
    const files = readdirSync(dir).filter((f) => f.endsWith('.in')).sort();
    if (files.length) return { path: join(dir, files[0]), id: files[0].replace(/\.in$/, '') };
  } catch { /* not present */ }
  return null;
}
function findInput(): { path: string; id: string } {
  if (process.argv[2]) {
    const p = process.argv[2];
    return { path: p, id: basename(p).replace(/\.in$/, '') };
  }
  for (const dir of [process.env.MAKEFUN_INPUT_DIR, '/input', './input']) {
    if (!dir) continue;
    const found = scanDir(dir);
    if (found) return found;
  }
  throw new Error('no input snapshot found');
}

const { path: inPath, id } = findInput();
const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const outPath = process.argv[3] ?? join(outDir, `${id}.out`);

const snap = JSON.parse(readFileSync(inPath, 'utf8'));
const games: any[] = snap.games ?? [];
const n = games.length ? (games[0].daily_visits?.length ?? 14) : 14;
const half = Math.floor(n / 2);

function driftOf(list: any[]): number {
  if (!list.length) return 1;
  let first = 0, second = 0;
  for (const g of list) {
    const d: number[] = g.daily_visits ?? [];
    for (let i = 0; i < d.length; i++) (i < half ? (first += d[i]) : (second += d[i]));
  }
  const mf = first / Math.max(1, list.length * half);
  const ms = second / Math.max(1, list.length * (n - half));
  return mf <= 0 ? 1 : ms / mf;
}
const drift = driftOf(games.filter((g) => g.visits >= 25000));
const driftAll = driftOf(games);

// ---- per-game features ----
type Cand = { id: string; p: number; b: number };
const cands: Cand[] = [];
for (const g of games) {
  if (!(g.visits < 25000)) continue;
  const d: number[] = g.daily_visits ?? [];
  const nz: [number, number][] = [];
  for (let i = 0; i < d.length; i++) if (d[i] > 0) nz.push([i, d[i]]);
  const k = nz.length;
  if (k === 0) continue;
  const xs = nz.map(([i]) => i);
  const ys = nz.map(([, v]) => Math.log(v));
  const [a, b] = theilSen(xs, ys);
  let b7 = b;
  if (nz.length >= 3) {
    const tail = nz.slice(-7);
    [, b7] = theilSen(tail.map(([i]) => i), tail.map(([, v]) => Math.log(v)));
  }
  const lvlFit = Math.exp(a + b * (n - 1));
  const lastVals = nz.slice(-3).map(([, v]) => v).sort((x, y) => x - y);
  const last3 = lastVals[Math.floor(lastVals.length / 2)];
  const shareLast3 = nz.slice(-3).reduce((s, [, v]) => s + v, 0) / Math.max(1, g.visits);
  const lvl = k > 4 ? lvlFit : last3;
  const vals = nz.map(([, v]) => v).sort((x, y) => x - y);
  const spike = vals.length > 1 ? vals[vals.length - 1] / Math.max(1, vals[vals.length - 2]) : 1;
  let inc = 0;
  for (let j = 1; j < nz.length; j++) if (nz[j][1] > nz[j - 1][1]) inc++;
  const cons = inc / Math.max(1, nz.length - 1);
  let jump = 1;
  for (let j = 1; j < nz.length; j++) {
    if (nz[j][0] === nz[j - 1][0] + 1) jump = Math.max(jump, nz[j][1] / Math.max(1, nz[j - 1][1]));
  }
  const res = ys.map((y, i) => y - (a + b * xs[i]));
  const resid = Math.sqrt(res.reduce((s, r) => s + r * r, 0) / Math.max(1, res.length));
  const lvlRatio = clamp(last3 / Math.max(1, lvlFit), 0.05, 20);
  const bc = k > 4 ? clamp(b, -0.05, 0.18) : 0.04;
  const mult = Math.exp(bc);
  let fut = 0, cur = lvl;
  for (let t = 0; t < 30; t++) { cur *= mult; fut += cur; }
  const need = 100000 - g.visits;
  const fav = g.favorites / Math.max(1, g.visits);
  const trend = k >= 2 ? Math.log(nz[nz.length - 1][1] / Math.max(1, nz[0][1])) : 0;
  let p: number;
  if (k > 4) {
    p = logitProb(GROWER, [
      Math.log(Math.max(0.01, fut / need)),
      Math.log(Math.max(1, lvl)),
      bc,
      clamp(b7, -0.05, 0.25),
      fav,
      Math.log(Math.max(0.5, g.avg_session_min)),
      Math.log(g.days_since_release + 1),
      Math.log(Math.max(1, spike)),
      drift,
      driftAll,
      Math.log(Math.max(1, need)),
      cons,
      Math.log(Math.max(1, jump)),
      resid,
      Math.log(lvlRatio),
      shareLast3,
    ]);
  } else {
    p = logitProb(LAUNCH, [
      Math.log(Math.max(0.05, need / Math.max(1, 30 * last3))),
      Math.log(Math.max(1, last3)),
      fav,
      Math.log(Math.max(0.5, g.avg_session_min)),
      Math.log(g.days_since_release + 1),
      drift,
      trend,
    ]);
  }
  cands.push({ id: String(g.id), p, b: bc });
}

// ---- week gate: no-breakout weeks are slower and weaker still ----
const bs = cands.map((c) => c.b);
const medB = bs.length ? median(bs) : 0;
const fracHot = bs.length ? bs.filter((x) => x > 0.05).length / bs.length : 0;
const gated = medB < -0.005 && fracHot < 0.08;

// ---- rank and choose list length by Monte Carlo pass probability ----
// Scoring is per-case pass/fail against a bar (checker score >= 0.4), and in
// weeks with few true breakouts extra wrong picks dilute the denominator,
// so maximising the probability of clearing the bar beats maximising the
// expected score. expScore is kept only as a tie-breaker.
cands.sort((x, y) => (y.p - x.p) || (x.id < y.id ? -1 : 1));
let picks: string[] = [];
if (!gated && cands.length) {
  const S = 4000;
  const rng = mulberry32(12345);
  const N = cands.length;
  const probs = cands.map((c) => c.p);
  const cumW = [0];
  for (let i = 0; i < 10; i++) cumW.push(cumW[i] + WARR[i]);
  const expScore = new Array(11).fill(0);
  const passFreq = new Array(11).fill(0);
  for (let s = 0; s < S; s++) {
    let B = 0;
    const isBo: boolean[] = new Array(N);
    for (let i = 0; i < N; i++) {
      const hit = rng() < probs[i];
      isBo[i] = hit;
      if (hit) B++;
    }
    // earned prefix over the ranked top 10
    let earned = 0;
    for (let k = 0; k < 10; k++) {
      if (isBo[k]) earned += WARR[k];
      const m = Math.max(k + 1, Math.min(B, 10));
      const score = earned / cumW[m];
      expScore[k + 1] += score;
      if (score >= 0.4) passFreq[k + 1]++;
    }
    if (B === 0) { expScore[0] += 1; passFreq[0]++; }
  }
  for (let k = 0; k <= 10; k++) { expScore[k] /= S; passFreq[k] /= S; }
  let bestK = 0;
  for (let k = 1; k <= 10; k++) {
    if (passFreq[k] > passFreq[bestK] + 1e-9
      || (Math.abs(passFreq[k] - passFreq[bestK]) <= 1e-9 && expScore[k] > expScore[bestK])) {
      bestK = k;
    }
  }
  picks = cands.slice(0, bestK).map((c) => c.id);
}

try { mkdirSync(join(outPath, '..'), { recursive: true }); } catch { /* ignore */ }
writeFileSync(outPath, `${JSON.stringify({ ranked: picks })}\n`);
