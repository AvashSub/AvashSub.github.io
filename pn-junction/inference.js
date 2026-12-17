// JavaScript port of the notebook's forward model, VAE decoder and posterior sampler (same equations, same settings).
const NX = 128, NV = 50, NZ = 4, EPS = 11.7 * 8.8541878128e-12, Q = 1.602176634e-19, AREA = 1e-6, V_BI = 0.8;
const DEPTH = Array.from({ length: NX }, (_, i) => (i * 3e-6) / (NX - 1));   // m
const BIAS = Array.from({ length: NV }, (_, i) => (i * 5) / (NV - 1));       // V

// latent z -> log10 N (cm^-3): two matrix multiplies, clamped to the training range
function decode(m, z) {
  const h = m.b1.map((b, i) => { for (let j = 0; j < NZ; j++) b += m.W1[i * NZ + j] * z[j]; return Math.max(b, 0); });
  return m.b2.map((b, i) => {
    for (let j = 0; j < h.length; j++) b += m.W2[i * h.length + j] * h[j];
    return Math.min(17, Math.max(15, b * m.sd + m.mu));
  });
}

// log10 N (cm^-3) -> depletion width W (m) at each bias: where (q/eps) * integral of x N dx reaches V_bi + V_R
function depletion(logN) {
  const W = []; let phi = 0, i = 0, next = 0, f = 0;
  for (const v of BIAS) {
    while (next < V_BI + v) {
      phi = next; i++;
      const f1 = DEPTH[i] * 10 ** (logN[i] + 6);
      next = phi + (Q / EPS) * 0.5 * (f + f1) * (DEPTH[i] - DEPTH[i - 1]); f = f1;
    }
    W.push(DEPTH[i - 1] + ((V_BI + v - phi) / (next - phi)) * (DEPTH[i] - DEPTH[i - 1]));
  }
  return W;
}
const capacitance = (logN) => depletion(logN).map((w) => (EPS * AREA) / w);   // F

const randn = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

// Tempered Monte Carlo: yields after each of the 30 steps, so the page can draw the samples closing in
function* infer(m, C, K = 256, stages = 30, moves = 10) {
  const y = C.map(Math.log), s2 = 2 * m.sigma ** 2, L = m.prior_chol;
  const misfit = (z) => capacitance(decode(m, z)).reduce((a, c, i) => a + (Math.log(c) - y[i]) ** 2, 0);
  const logPrior = (z) => {                                    // solve L u = z - mean; log p = -|u|^2 / 2
    const u = []; let s = 0;
    for (let i = 0; i < NZ; i++) {
      let r = z[i] - m.prior_mean[i];
      for (let j = 0; j < i; j++) r -= L[i * NZ + j] * u[j];
      u.push(r / L[i * NZ + i]); s += u[i] ** 2;
    }
    return -s / 2;
  };
  let S = Array.from({ length: K }, () => {
    const e = m.prior_mean.map(randn);
    const z = m.prior_mean.map((mu, i) => { for (let j = 0; j <= i; j++) mu += L[i * NZ + j] * e[j]; return mu; });
    return { z, r: misfit(z), p: logPrior(z) };
  });
  for (let t = 0, b = 0; t < stages; t++) {
    const bNew = 10 ** (-4 + (4 * t) / (stages - 1)), rMin = Math.min(...S.map((s) => s.r));
    let sum = 0; const cdf = S.map((s) => (sum += Math.exp((-(bNew - b) * (s.r - rMin)) / s2)));
    S = S.map(() => { const u = Math.random() * sum; return S[cdf.findIndex((c) => c > u)]; });   // resample by likelihood
    b = bNew;
    for (let k = 0; k < moves; k++) {                          // Metropolis moves
      const i1 = 1 + Math.floor(Math.random() * (K - 1)), i2 = 1 + Math.floor(Math.random() * (K - 1));
      S = S.map((s, i) => {
        const g = 0.2 ** Math.random(), a = S[(i + i1) % K].z, c = S[(i + i2) % K].z;
        const z = s.z.map((v, j) => v + g * (a[j] - c[j]) + 1e-3 * randn()), r = misfit(z), p = logPrior(z);
        return Math.random() < Math.exp((b * (s.r - r)) / s2 + p - s.p) ? { z, r, p } : s;
      });
    }
    yield S;
  }
}

// samples -> 5, 50, 95% quantiles of log10 N at each depth, and the best chi^2 per point
function summarize(m, S) {
  const P = S.map((s) => decode(m, s.z)), at = (a, q) => a[Math.round(q * (a.length - 1))];
  const cols = DEPTH.map((_, i) => P.map((p) => p[i]).sort((a, b) => a - b));
  return { P, lo: cols.map((c) => at(c, 0.05)), mid: cols.map((c) => at(c, 0.5)), hi: cols.map((c) => at(c, 0.95)),
           chi2: Math.min(...S.map((s) => s.r)) / (NV * m.noise ** 2) };
}

// compare with the true profile over the probed depths: rms error of the median, and how much of the truth the band holds
function score(truth, r) {
  const W = depletion(truth); let e = 0, inside = 0, n = 0;
  DEPTH.forEach((d, i) => {
    if (d < W[0] || d > W[NV - 1]) return;
    n++; e += (10 ** (r.mid[i] - truth[i]) - 1) ** 2; inside += truth[i] >= r.lo[i] && truth[i] <= r.hi[i];
  });
  return { err: Math.sqrt(e / n), inside: inside / n };
}

// preset profiles: log10 N (cm^-3) as a function of depth in um
const bump = (x, c, w) => Math.exp(-((x - c) ** 2) / (2 * w * w));
const PRESETS = {
  uniform: () => 1e16,
  ramp: (x) => 4e15 + 8e15 * x,
  implant: (x) => 4e15 + 3e16 * bump(x, 0.9, 0.35),
  step: (x) => 2.5e16 - 2e16 / (1 + Math.exp(-(x - 0.6) / 0.1)),
  "double implant": (x) => 3.4e15 * (1 + 5 * bump(x, 0.73, 0.12) + 5 * bump(x, 1.23, 0.12)),
  "buried dip": (x) => 1e16 * (1 - 0.75 * bump(x, 0.58, 0.08)),
  "thin spike": (x) => 1e16 * (1 + 8 * bump(x, 0.5, 0.03)),
  ripple: (x) => 1e16 * 10 ** (0.25 * Math.sin((2 * Math.PI * (x - 0.32)) / 0.33)),
};
const preset = (name) => DEPTH.map((d) => Math.log10(Math.min(1e17, Math.max(1e15, PRESETS[name](d * 1e6)))));

if (typeof module !== "undefined") module.exports = { decode, depletion, capacitance, infer, summarize, score, preset, PRESETS, randn, DEPTH, NV };
