// Interactive demo: set a hidden profile, "measure" its C-V curve, and watch the VAE posterior close in on it.
(async () => {
  const $ = (id) => document.getElementById(id);
  const m = await (await fetch("decoder.json")).json();
  const VAE = "#ff7f0e", INK = "#1c2024", MUTED = "#5d6670";
  let truth, noise, result = null, samples = null, run = 0, timer;
  const remeasure = () => (noise = Array.from({ length: NV }, () => 1 + m.noise * randn()));

  // ---- plotting: one small helper that maps data to canvas pixels ----
  function axes(cv, xr, yr, { log, xlab, ylab, yt }) {
    const w = cv.clientWidth, h = cv.clientHeight, dpr = devicePixelRatio || 1, g = cv.getContext("2d");
    cv.width = w * dpr; cv.height = h * dpr; g.scale(dpr, dpr); g.font = "12px system-ui, sans-serif";
    const box = { l: 50, r: w - 10, t: 24, b: h - 38 };
    const X = (x) => box.l + ((x - xr[0]) / (xr[1] - xr[0])) * (box.r - box.l);
    const Y = (y) => box.b - ((y - yr[0]) / (yr[1] - yr[0])) * (box.b - box.t);
    g.strokeStyle = "#9aa1a9"; g.fillStyle = MUTED; g.lineWidth = 1;
    g.beginPath(); g.moveTo(box.l, box.t); g.lineTo(box.l, box.b); g.lineTo(box.r, box.b); g.stroke();   // axes only, no grid
    for (const y of yt) {
      g.beginPath(); g.moveTo(box.l - 4, Y(y)); g.lineTo(box.l, Y(y)); g.stroke();   // tick mark
      g.textAlign = "right"; g.fillText(log ? "10" : y, box.l - (log ? 18 : 6), Y(y) + 4);
      if (log) { g.font = "9px system-ui, sans-serif"; g.fillText(y, box.l - 6, Y(y) - 2); g.font = "12px system-ui, sans-serif"; }
    }
    g.textAlign = "center";
    for (let x = xr[0]; x <= xr[1]; x++) g.fillText(x, X(x), box.b + 16);
    g.fillText(xlab, (box.l + box.r) / 2, h - 5); g.textAlign = "left"; g.fillText(ylab, 4, 13);
    const line = (xs, ys, color, width, alpha = 1) => {
      g.beginPath(); xs.forEach((x, i) => g.lineTo(X(x), Y(ys[i])));
      g.globalAlpha = alpha; g.strokeStyle = color; g.lineWidth = width; g.lineJoin = "round"; g.stroke(); g.globalAlpha = 1;
    };
    return { g, X, Y, box, line };
  }
  const um = DEPTH.map((d) => d * 1e6), pF = (C) => C.map((c) => c * 1e12);
  const profileAxes = { log: true, xlab: "depth (µm)", ylab: "doping N (cm⁻³)", yt: [15, 16, 17] };

  function draw() {
    const W = depletion(truth), p = axes($("plotN"), [0, 3], [14.95, 17.05], profileAxes);
    p.g.fillStyle = "rgba(128,128,128,.2)"; p.g.fillRect(p.X(W[0] * 1e6), p.box.t, p.X(W[NV - 1] * 1e6) - p.X(W[0] * 1e6), p.box.b - p.box.t);
    if (samples) samples.forEach((s) => p.line(um, s, VAE, 1, 0.12));
    if (result) {
      p.g.beginPath(); um.forEach((x, i) => p.g.lineTo(p.X(x), p.Y(result.hi[i])));
      for (let i = um.length - 1; i >= 0; i--) p.g.lineTo(p.X(um[i]), p.Y(result.lo[i]));
      p.g.globalAlpha = 0.35; p.g.fillStyle = VAE; p.g.fill(); p.g.globalAlpha = 1; p.line(um, result.mid, VAE, 2);
    }
    p.line(um, truth, INK, 2.5);
    const C = pF(capacitance(truth)), top = Math.ceil(C[0] / 100) * 100 + 100, step = top > 600 ? 200 : 100;
    const c = axes($("plotC"), [0, 5], [0, top], { xlab: "reverse voltage (V)", ylab: "capacitance (pF)", yt: Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step) });
    if (samples) samples.forEach((s) => c.line(BIAS, pF(capacitance(s)), VAE, 1, 0.15));
    if (result) c.line(BIAS, pF(capacitance(result.best)), VAE, 2);
    c.g.fillStyle = INK;
    C.forEach((v, i) => { c.g.beginPath(); c.g.arc(c.X(BIAS[i]), c.Y(v * noise[i]), 2.2, 0, 7); c.g.fill(); });
  }

  // ---- inference: one tempering step per frame, so the samples visibly collapse ----
  function invert() {
    const id = ++run, it = infer(m, capacitance(truth).map((c, i) => c * noise[i])); result = samples = null; tell();
    const step = () => {
      if (id !== run) return;                                  // the profile changed: drop this run
      const { value: S, done } = it.next();
      if (!done) { last = S; samples = S.filter((_, i) => i % 4 === 0).map((s) => decode(m, s.z)); draw(); return requestAnimationFrame(step); }
      result = summarize(m, last); result.best = decode(m, last.reduce((a, b) => (a.r < b.r ? a : b)).z); samples = null; draw(); tell();
    };
    let last; requestAnimationFrame(step);
  }
  function tell() {
    const v = $("verdict");
    if (!result) { ["chi2", "err", "inside"].forEach((k) => ($(k).textContent = "…")); v.className = "verdict"; v.textContent = "Inferring the profile from the curve…"; return; }
    const { err, inside } = score(truth, result), rings = result.chi2 > m.alarm, wrong = err > 0.1;
    $("chi2").textContent = result.chi2.toFixed(2); $("err").textContent = (100 * err).toFixed(err < 0.1 ? 1 : 0) + "%"; $("inside").textContent = Math.round(100 * inside) + "%";
    [v.className, v.textContent] = rings
      ? ["verdict warn", "⚠ Alarm: the curve doesn't fit, so don't trust this answer. " + (wrong ? "Good call: the profile is wrong." : "A false alarm this time: the profile is right.")]
      : wrong ? ["verdict bad", "✕ Silent failure: the curve fits, but the profile is wrong. Nothing in the data warns you."]
              : ["verdict good", "✓ The curve fits, and the profile is right where the data can see."];
  }

  // ---- controls ----
  function set(logN, { wait = 0, from = null } = {}) {
    truth = logN; run++; result = samples = null; draw(); tell();
    document.querySelectorAll("#presets button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.p === from));
    clearTimeout(timer); timer = setTimeout(invert, wait);
  }
  document.querySelectorAll("#presets button").forEach((b) => b.addEventListener("click", () => { remeasure(); set(preset(b.dataset.p), { from: b.dataset.p }); }));
  const sliders = [...document.querySelectorAll("#latents input")];
  sliders.forEach((s) => s.addEventListener("input", () => set(decode(m, sliders.map((e) => +e.value)), { wait: 200 })));

  const cv = $("plotN"); let prev = null;                      // draw a profile by dragging
  const at = (e) => {
    const r = cv.getBoundingClientRect(), f = (e.clientX - r.left - 50) / (r.width - 60), y = (r.height - 38 - (e.clientY - r.top)) / (r.height - 62);
    return [Math.round(Math.min(1, Math.max(0, f)) * (DEPTH.length - 1)), Math.min(17, Math.max(15, 14.95 + 2.1 * y))];
  };
  cv.addEventListener("pointerdown", (e) => { cv.setPointerCapture(e.pointerId); prev = at(e); });
  cv.addEventListener("pointermove", (e) => {
    const [i, y] = at(e);
    $("readout").textContent = `depth ${um[i].toFixed(2)} µm: true N = ${(10 ** truth[i]).toExponential(1)}` + (result ? `, inferred ${(10 ** result.lo[i]).toExponential(1)} to ${(10 ** result.hi[i]).toExponential(1)} cm⁻³` : " cm⁻³");
    if (!prev) return;
    const [i0, y0] = prev, next = truth.slice(), n = Math.abs(i - i0) || 1;
    for (let k = 0; k <= n; k++) next[Math.round(i0 + ((i - i0) * k) / n)] = y0 + ((y - y0) * k) / n;
    prev = [i, y]; set(next, { wait: 250 });
  });
  ["pointerup", "pointercancel"].forEach((t) => cv.addEventListener(t, () => (prev = null)));
  addEventListener("resize", draw);

  remeasure(); set(preset("implant"), { from: "implant" });
})();
