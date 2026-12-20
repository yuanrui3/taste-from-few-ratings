// The model that learns from post ratings; the same equations as class Learner in experiments/feed_light.py:
//   y = m + h (g - g0) b + f(z) + account + noise,  m ~ N(g0, 4), b ~ N(1, 0.25), f linear-kernel GP.
export const START = [1, 0.5, 1.5];
const GRID = [];
for (const sf of [0.25, 1, 4]) for (const su of [0, 0.5, 1.5]) for (const sn of [0.5, 1, 2, 4]) GRID.push([sf, su, sn]);
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function solve(K, n, r) { // Cholesky in place; returns K^-1 r and the log marginal likelihood
  for (let j = 0; j < n; j++) {
    let d = K[j * n + j]; for (let k = 0; k < j; k++) d -= K[j * n + k] ** 2;
    d = Math.sqrt(d); K[j * n + j] = d;
    for (let i = j + 1; i < n; i++) { let s = K[i * n + j]; for (let k = 0; k < j; k++) s -= K[i * n + k] * K[j * n + k]; K[i * n + j] = s / d; }
  }
  const a = Float64Array.from(r); let ld = 0;
  for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) a[i] -= K[i * n + k] * a[k]; a[i] /= K[i * n + i]; ld += Math.log(K[i * n + i]); }
  let q = 0; for (let i = 0; i < n; i++) q += a[i] * a[i];
  for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) a[i] -= K[k * n + i] * a[k]; a[i] /= K[i * n + i]; }
  return { a, ml: -0.5 * q - ld };
}

export class Learner {
  constructor(T) { this.T = T; this.mu = Float64Array.from(T.mu); this.hyp = START; this.rows = []; this.a = null; }
  prep(r) { // r: {z, h, g, acct}
    const z = new Float64Array(this.mu.length); for (let i = 0; i < z.length; i++) z[i] = (r.z[i] - this.mu[i]) / this.T.scale;
    return { z, d: r.h * (r.g - this.T.g0), acct: r.acct };
  }
  cov(p, q, zz, [sf, su]) { const f = this.T.use_f; return 4 + 0.25 * p.d * q.d + (f ? sf * zz + (p.acct === q.acct ? su : 0) : 0); }
  fit(rows, tune = true) { // rows also carry y
    const n = rows.length; this.rows = rows.map((r) => this.prep(r)); this.a = null; if (!n) return this;
    const P = this.rows, ZZ = new Float64Array(n * n), res = P.map((p, i) => rows[i].y - this.T.g0 - p.d);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) ZZ[i * n + j] = ZZ[j * n + i] = dot(P[i].z, P[j].z);
    let best = null; const tries = n < 20 ? [START] : tune ? GRID : [this.hyp];
    for (const hyp of tries) {
      const K = new Float64Array(n * n);
      for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) K[i * n + j] = this.cov(P[i], P[j], ZZ[i * n + j], hyp) + (i === j ? hyp[2] : 0);
      const s = solve(K, n, res); if (!best || s.ml > best.ml) best = { ...s, hyp };
    }
    this.hyp = best.hyp; this.a = best.a; return this;
  }
  predict(r) {
    const p = this.prep(r); let v = this.T.g0 + p.d;
    if (this.a) this.rows.forEach((q, i) => { v += this.cov(p, q, dot(p.z, q.z), this.hyp) * this.a[i]; });
    return Math.min(10, Math.max(0, v));
  }
}

const ranks = (v) => { const o = v.map((x, i) => [x, i]).sort((a, b) => a[0] - b[0]), r = []; for (let i = 0; i < o.length;) { let j = i; while (j < o.length && o[j][0] === o[i][0]) j++; for (let k = i; k < j; k++) r[o[k][1]] = (i + j - 1) / 2; i = j; } return r; };
export function spearman(a, b) {
  const x = ranks(a), y = ranks(b), n = x.length, m = (n - 1) / 2; let xy = 0, xx = 0, yy = 0;
  for (let i = 0; i < n; i++) { xy += (x[i] - m) * (y[i] - m); xx += (x[i] - m) ** 2; yy += (y[i] - m) ** 2; }
  return xx && yy ? xy / Math.sqrt(xx * yy) : 0;
}
