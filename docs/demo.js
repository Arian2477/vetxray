/* VetXRay in-browser demo.
 * The radiograph never leaves the device: decoding, pre-processing and both networks run here (onnxruntime-web).
 * Pre-processing is a line-by-line port of panje/app.py (decode -> trim borders -> percentile window ->
 * Lanczos letterbox to 512 px), so the films match the ones the model was trained on.
 */
(() => {
  "use strict";
  const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  const MAX_BYTES = 40 * 1024 * 1024, MIN_SIDE = 128, MIN_LONG_SIDE = 256, SIZE = 512;
  const NAMES = {
    cardiomegaly: "Cardiomegaly", alveolar_pattern: "Alveolar pattern", bronchial_pattern: "Bronchial pattern",
    pleural_effusion: "Pleural effusion", mass: "Mass", interstitial_pattern: "Interstitial pattern",
    pneumothorax: "Pneumothorax",
  };
  const REJECT = {
    too_large: "The file is larger than 40 MB.",
    unreadable: "The file could not be read. Please upload a JPEG, PNG or WebP image.",
    dicom: "DICOM files are not supported in the browser demo yet. Please export the film as PNG or JPEG.",
    too_small: "The image is too small. Please upload a larger image (long side at least 256 pixels).",
    colour_photo: "This is a colour image, not a radiograph. Only dog and cat chest X-rays are accepted.",
    blank: "The image is almost uniform and has too little detail.",
    not_chest: "This was not recognised as a dog or cat chest radiograph. Only thoracic films " +
               "(lateral or DV/VD view) can be analysed.",
  };

  // ------------------------------------------------------------ small numpy / python helpers
  const roundHalfEven = (x) => {                         // Python round() and np.round()
    const r = Math.round(x);
    return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  };
  function percentiles(values, qs) {                     // np.percentile, linear interpolation
    const s = Float32Array.from(values).sort();
    return qs.map((q) => {
      const pos = (s.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.min(lo + 1, s.length - 1);
      return s[lo] + (s[hi] - s[lo]) * (pos - lo);
    });
  }
  function sub(a, h, w, step) {                          // a[::step, ::step]
    const out = [];
    for (let y = 0; y < h; y += step) for (let x = 0; x < w; x += step) out.push(a[y * w + x]);
    return out;
  }

  // ------------------------------------------------------------ PIL Lanczos resample (float images)
  const sinc = (x) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
  const lanczos = (x) => (x > -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0);
  function coeffs(inSize, outSize) {
    const scale = inSize / outSize, filterscale = Math.max(scale, 1), support = 3 * filterscale;
    const res = [];
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale, ss = 1 / filterscale;
      const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
      const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
      const k = [];
      let total = 0;
      for (let x = xmin; x < xmax; x++) { const w = lanczos((x - center + 0.5) * ss); k.push(w); total += w; }
      res.push({ xmin, k: k.map((w) => (total ? w / total : 0)) });
    }
    return res;
  }
  function resize(src, h, w, nh, nw) {                  // horizontal pass, then vertical (as PIL)
    const ch = coeffs(w, nw), tmp = new Float64Array(h * nw);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < nw; x++) {
        const { xmin, k } = ch[x];
        let s = 0;
        for (let i = 0; i < k.length; i++) s += src[y * w + xmin + i] * k[i];
        tmp[y * nw + x] = Math.fround(s);
      }
    const cv = coeffs(h, nh), out = new Float32Array(nh * nw);
    for (let y = 0; y < nh; y++) {
      const { xmin, k } = cv[y];
      for (let x = 0; x < nw; x++) {
        let s = 0;
        for (let i = 0; i < k.length; i++) s += tmp[(xmin + i) * nw + x] * k[i];
        out[y * nw + x] = s;
      }
    }
    return out;
  }

  // ------------------------------------------------------------ pre-processing (port of panje/app.py)
  function colourfulness(rgb, h, w) {                    // Hasler-Suesstrunk on rgb[::2, ::2]
    const rg = [], yb = [];
    for (let y = 0; y < h; y += 2)
      for (let x = 0; x < w; x += 2) {
        const i = (y * w + x) * 3, r = rgb[i], g = rgb[i + 1], b = rgb[i + 2];
        rg.push(r - g); yb.push(0.5 * (r + g) - b);
      }
    const stats = (a) => { let m = 0; for (const v of a) m += v; m /= a.length;
      let s = 0; for (const v of a) s += (v - m) ** 2; return [m, Math.sqrt(s / a.length)]; };
    const [mrg, srg] = stats(rg), [myb, syb] = stats(yb);
    return Math.hypot(srg, syb) + 0.3 * Math.hypot(mrg, myb);
  }
  function trimBorders(a, h, w, tol) {
    const rowStd = (y) => { let m = 0, s = 0; for (let x = 0; x < w; x++) m += a[y * w + x]; m /= w;
      for (let x = 0; x < w; x++) s += (a[y * w + x] - m) ** 2; return Math.sqrt(s / w); };
    const colStd = (x) => { let m = 0, s = 0; for (let y = 0; y < h; y++) m += a[y * w + x]; m /= h;
      for (let y = 0; y < h; y++) s += (a[y * w + x] - m) ** 2; return Math.sqrt(s / h); };
    const rows = [], cols = [];
    for (let y = 0; y < h; y++) if (rowStd(y) > tol) rows.push(y);
    for (let x = 0; x < w; x++) if (colStd(x) > tol) cols.push(x);
    if (rows.length < h * 0.3 || cols.length < w * 0.3) return { a, h, w };
    const y0 = rows[0], y1 = rows[rows.length - 1], x0 = cols[0], x1 = cols[cols.length - 1];
    const nh = y1 - y0 + 1, nw = x1 - x0 + 1, out = new Float32Array(nh * nw);
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) out[y * nw + x] = a[(y + y0) * w + x + x0];
    return { a: out, h: nh, w: nw };
  }
  function windowPercentile(a, h, w) {
    let [lo, hi] = percentiles(sub(a, h, w, 4), [0.5, 99.5]);
    if (hi - lo < 1e-6) { lo = Infinity; hi = -Infinity; for (const v of a) { lo = Math.min(lo, v); hi = Math.max(hi, v); } hi += 1e-6; }
    return a.map((v) => Math.min(Math.max((v - lo) / (hi - lo), 0), 1));
  }
  function toFilm(a, h, w) {
    const win = windowPercentile(a, h, w), s = SIZE / Math.max(h, w);
    const nh = Math.max(1, roundHalfEven(h * s)), nw = Math.max(1, roundHalfEven(w * s));
    const small = resize(win, h, w, nh, nw), film = new Uint8Array(SIZE * SIZE);
    const top = Math.floor((SIZE - nh) / 2), left = Math.floor((SIZE - nw) / 2);
    for (let y = 0; y < nh; y++)
      for (let x = 0; x < nw; x++)
        film[(y + top) * SIZE + x + left] = roundHalfEven(Math.min(Math.max(small[y * nw + x], 0), 1) * 255);
    return film;
  }

  async function decode(file) {
    const buf = new Uint8Array(await file.arrayBuffer());
    const magic = String.fromCharCode(...buf.slice(128, 132));
    if (/\.(dcm|dicom)$/i.test(file.name) || magic === "DICM") throw new Error("dicom");
    let bmp;
    try { bmp = await createImageBitmap(file, { imageOrientation: "from-image" }); }
    catch { throw new Error("unreadable"); }
    let w = bmp.width, h = bmp.height;
    const s = Math.min(1, 2048 / Math.max(w, h));                   // PIL thumbnail((2048, 2048))
    w = Math.max(1, Math.round(w * s)); h = Math.max(1, Math.round(h * s));
    const c = new OffscreenCanvas(w, h), ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, 0, 0, w, h);
    const px = ctx.getImageData(0, 0, w, h).data;
    const rgb = new Float32Array(w * h * 3), gray = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const al = px[i * 4 + 3] / 255;                               // transparent -> black, as in the app
      const r = Math.round(px[i * 4] * al), g = Math.round(px[i * 4 + 1] * al), b = Math.round(px[i * 4 + 2] * al);
      rgb[i * 3] = r; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b;
      gray[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16;  // PIL convert("L")
    }
    const colour = colourfulness(rgb, h, w);
    return { ...trimBorders(gray, h, w, 3.0), colour };
  }

  function rot90(film, k) {                              // np.rot90(film, k): counter-clockwise
    const n = SIZE, out = new Uint8Array(n * n);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        let v;
        if (k === 0) v = film[i * n + j];
        else if (k === 1) v = film[j * n + (n - 1 - i)];
        else if (k === 2) v = film[(n - 1 - i) * n + (n - 1 - j)];
        else v = film[(n - 1 - j) * n + i];
        out[i * n + j] = v;
      }
    return out;
  }

  // ------------------------------------------------------------ models
  let sessions = null, meta = null;
  async function fetchWithProgress(url, onBytes) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`could not download ${url}`);
    const reader = r.body.getReader(), parts = [];
    let n = 0;
    for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; onBytes(value.length); }
    const out = new Uint8Array(n);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }
  async function loadModels(onProgress) {
    if (sessions) return;
    ort.env.wasm.wasmPaths = ORT_DIST;
    meta = await (await fetch("models/meta.json")).json();
    const total = 81e6;
    let got = 0;
    const tick = (b) => { got += b; onProgress(Math.min(got / total, 1)); };
    const [g, f] = await Promise.all([fetchWithProgress("models/gate.onnx", tick),
                                      fetchWithProgress("models/findings.onnx", tick)]);
    const opt = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    sessions = { gate: await ort.InferenceSession.create(g, opt), find: await ort.InferenceSession.create(f, opt) };
  }
  const toTensor = (films) => {                          // list of uint8 films -> (B, 1, 512, 512) float in [0, 1]
    const t = new Float32Array(films.length * SIZE * SIZE);
    films.forEach((f, b) => { for (let i = 0; i < f.length; i++) t[b * SIZE * SIZE + i] = f[i] / 255; });
    return new ort.Tensor("float32", t, [films.length, 1, SIZE, SIZE]);
  };

  async function analyze(file) {
    if (file.size > MAX_BYTES) return { status: "rejected", reason: "too_large" };
    let img;
    try { img = await decode(file); } catch (e) { return { status: "rejected", reason: e.message === "dicom" ? "dicom" : "unreadable" }; }
    const { a, h, w, colour } = img;
    if (Math.min(h, w) < MIN_SIDE || Math.max(h, w) < MIN_LONG_SIDE) return { status: "rejected", reason: "too_small" };
    if (colour > meta.gate.colour_threshold) return { status: "rejected", reason: "colour_photo" };
    const [lo, hi] = percentiles(a, [1, 99]);
    const s4 = Float32Array.from(sub(a, h, w, 4)), h4 = Math.ceil(h / 4), w4 = Math.ceil(w / 4);
    const levels = new Set(windowPercentile(s4, h4, w4).map((v) => roundHalfEven(v * 63)));
    if (hi - lo < 1e-6 * Math.max(1, Math.abs(hi)) || levels.size < 12) return { status: "rejected", reason: "blank" };

    const film = toFilm(a, h, w);
    const inv = film.map((v) => (v > 0 ? 255 - v : 0));
    const orient = [];
    for (const c of [film, inv]) for (let k = 0; k < 4; k++) orient.push(rot90(c, k));
    const pg = (await sessions.gate.run({ films: toTensor(orient) })).prob.data;
    let best = 0;
    for (let i = 1; i < pg.length; i++) if (pg[i] > pg[best]) best = i;
    if (pg[best] < meta.gate.p_threshold) return { status: "rejected", reason: "not_chest", gate: pg[best] };
    const chosen = orient[best];
    const out = await sessions.find.run({ film: toTensor([chosen]) });
    const dist = out.dist.data[0];
    if (dist > meta.gate.ood_threshold) return { status: "rejected", reason: "not_chest", gate: pg[best], dist };
    const findings = meta.labels.map((key, k) => {
      const score = out.probs.data[k], thr = meta.thresholds[key];
      return { key, k, name: NAMES[key] || key, score, thr, flagged: score >= thr, m: meta.test_metrics[key] || {} };
    });
    findings.sort((x, y) => (y.flagged - x.flagged) || (y.score / y.thr - x.score / x.thr));
    return { status: "ok", film: chosen, cam: out.cam.data, findings, inverted: best >= 4, rotated: (best % 4) * 90,
             gate: pg[best], dist };
  }

  // ------------------------------------------------------------ drawing
  function camUp(cam, k, gain = 1) {                     // (12, 12) -> (512, 512) bilinear, align_corners=False
    const n = 12, s = n / SIZE, out = new Float32Array(SIZE * SIZE), base = k * n * n;
    let mx = 1e-8;
    for (let y = 0; y < SIZE; y++) {
      const fy = Math.max((y + 0.5) * s - 0.5, 0), y0 = Math.min(Math.floor(fy), n - 1), y1 = Math.min(y0 + 1, n - 1), dy = fy - y0;
      for (let x = 0; x < SIZE; x++) {
        const fx = Math.max((x + 0.5) * s - 0.5, 0), x0 = Math.min(Math.floor(fx), n - 1), x1 = Math.min(x0 + 1, n - 1), dx = fx - x0;
        const v = (1 - dy) * ((1 - dx) * cam[base + y0 * n + x0] + dx * cam[base + y0 * n + x1]) +
                  dy * ((1 - dx) * cam[base + y1 * n + x0] + dx * cam[base + y1 * n + x1]);
        out[y * SIZE + x] = v; if (v > mx) mx = v;
      }
    }
    return out.map((v) => (v / mx) * gain);             // gain < 1 fades the map for findings below threshold
  }
  function draw(canvas, film, cam) {                     // grey film (+ red-yellow heat), cropped to the film
    let y0 = SIZE, y1 = -1, x0 = SIZE, x1 = -1;
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++)
      if (film[y * SIZE + x]) { y0 = Math.min(y0, y); y1 = Math.max(y1, y); x0 = Math.min(x0, x); x1 = Math.max(x1, x); }
    if (y1 < 0) { y0 = 0; y1 = SIZE - 1; x0 = 0; x1 = SIZE - 1; }
    const w = x1 - x0 + 1, h = y1 - y0 + 1;
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d"), img = ctx.createImageData(w, h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = (y + y0) * SIZE + x + x0, g = film[i] / 255, c = cam ? cam[i] : 0, o = (y * w + x) * 4;
        const base = g * (1 - 0.5 * c);
        img.data[o] = Math.min(base + c * 0.65, 1) * 255;
        img.data[o + 1] = Math.min(base + c * 0.55 * 0.65, 1) * 255;
        img.data[o + 2] = base * 255;
        img.data[o + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
  }

  // ------------------------------------------------------------ UI
  const $ = (id) => document.getElementById(id);
  const pct = (v) => `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`;
  // score / threshold -> a word, so a raw "43%" is not read as a probability
  const level = (f) => {
    const r = f.score / f.thr;
    if (r >= 2) return ["strong", "Score at least twice the threshold"];
    if (r >= 1) return ["borderline", "Score just above the threshold"];
    if (r >= 0.5) return ["below", "Score below the threshold"];
    return ["", ""];
  };
  const ppvText = (f) => (f.m.PPV != null ? `in testing, ${Math.round(f.m.PPV * 100)}% of these flags were confirmed` : "");
  function render(res) {
    const box = $("vx-result");
    box.hidden = false;
    if (res.status !== "ok") {
      box.innerHTML = `<div class="vx-reject"><b>Not analysed.</b> ${REJECT[res.reason]}</div>`;
      return;
    }
    const flagged = res.findings.filter((f) => f.flagged);
    const notes = [];
    if (res.rotated) notes.push(`the film was rotated ${res.rotated}° and has been turned upright`);
    if (res.inverted) notes.push("the film had inverted (negative) grey levels and has been corrected");
    box.innerHTML = `
      <div class="vx-grid">
        <figure><canvas id="vx-canvas"></canvas>
          <figcaption id="vx-cap"></figcaption></figure>
        <div>
          <p class="vx-summary">${flagged.length
            ? `<b>${flagged.length} finding${flagged.length > 1 ? "s" : ""} above threshold:</b></p>
              <ul class="vx-flags">${flagged.map((f) => `<li><b>${f.name}</b> <span class="vx-tag ${level(f)[0]}">${level(f)[0]}</span>
                <span class="vx-ppv">${ppvText(f)}</span></li>`).join("")}</ul><p class="vx-small">`
              + "A flag means \"worth a closer look\", not a diagnosis."
            : "<b>No finding above its threshold.</b> This does not mean the chest is normal: only 7 findings are scored."}</p>
          ${notes.length ? `<p class="vx-note">Note: ${notes.join("; ")}.</p>` : ""}
          <div class="vx-list">${res.findings.map((f) => `
            <button class="vx-row${f.flagged ? " on" : ""}" data-k="${f.k}" title="Show where the model looked for ${f.name}">
              <span class="vx-name">${f.name}</span>
              <span class="vx-bar"><i style="width:${Math.min(f.score / (2 * f.thr), 1) * 100}%"></i><em></em></span>
              <span class="vx-score">${pct(f.score)}</span>
              <span class="vx-tag ${level(f)[0]}" title="${level(f)[1]}">${level(f)[0]}</span>
            </button>`).join("")}</div>
          <p class="vx-small">Bar: model score relative to the finding's threshold (the tick in the middle), chosen on
          validation films. Scores are not calibrated probabilities: compare them with the threshold, not with 50%.
          Click a finding to see its heat map (Grad-CAM); for findings below threshold the map is faded, because it
          only shows where the model looked, not that it found anything.</p>
        </div>
      </div>`;
    const show = (k) => {
      const f = res.findings.find((x) => x.k === k);
      const r = f.score / f.thr;
      draw($("vx-canvas"), res.film, camUp(res.cam, k, f.flagged ? 1 : Math.max(0, r) * 0.6));
      const stats = f.m.AUC ? ` Test ROC-AUC ${f.m.AUC.toFixed(2)}, sensitivity ${f.m.sensitivity.toFixed(2)}` +
        (f.m.PPV != null ? `, PPV ${f.m.PPV.toFixed(2)}.` : ".") : "";
      $("vx-cap").innerHTML = f.flagged
        ? `Heat map: where the model found evidence for "${f.name}".${stats}`
        : `<span class="vx-warn">"${f.name}" is ${r < 0.5 ? "far " : ""}below its threshold: this heat map is faded and
           not meaningful.</span>${stats}`;
      box.querySelectorAll(".vx-row").forEach((b) => b.classList.toggle("sel", +b.dataset.k === k));
    };
    box.querySelectorAll(".vx-row").forEach((b) => b.addEventListener("click", () => show(+b.dataset.k)));
    show(res.findings[0].k);
  }

  async function handle(file) {
    if (!file) return;
    const status = $("vx-status");
    $("vx-result").hidden = true;
    try {
      if (!sessions) {
        status.textContent = "Downloading the model (about 80 MB, only the first time)…";
        await loadModels((p) => { status.textContent = `Downloading the model… ${Math.round(p * 100)}%`; });
      }
      status.textContent = "Analysing in your browser…";
      await new Promise((r) => setTimeout(r, 30));
      const t0 = performance.now(), res = await analyze(file);
      status.textContent = res.status === "ok" ? `Done in ${((performance.now() - t0) / 1000).toFixed(1)} s.` : "";
      render(res);
    } catch (e) {
      console.error(e);
      status.textContent = "Something went wrong: " + e.message;
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    const input = $("vx-file"), drop = $("vx-drop");
    input.addEventListener("change", () => handle(input.files[0]));
    ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => handle(e.dataTransfer.files[0]));
  });
  window.VX = { decode, toFilm, analyze, loadModels, handle };   // for testing from the console
})();
