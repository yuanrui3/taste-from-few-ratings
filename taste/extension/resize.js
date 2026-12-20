// Fits a picture into the model's 224 x 224 input the way the Python pipeline does (Pillow's bicubic with
// antialiasing), so that the browser's codes match the ones the model was trained on.
(() => {
  const cubic = (x) => { x = Math.abs(x); return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0; };
  function weights(inN, outN) {
    const scale = inN / outN, fs = Math.max(scale, 1), sup = 2 * fs, out = [];
    for (let i = 0; i < outN; i++) {
      const c = (i + 0.5) * scale, a = Math.max(0, Math.trunc(c - sup + 0.5)), b = Math.min(inN, Math.trunc(c + sup + 0.5));
      const w = new Float64Array(b - a); let s = 0;
      for (let j = a; j < b; j++) s += w[j - a] = cubic((j + 0.5 - c) / fs);
      for (let j = 0; j < w.length; j++) w[j] /= s;
      out.push([a, w]);
    }
    return out;
  }
  const clamp = (v) => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));
  function resize(px, w, h, W, H) { // RGBA in, RGB out
    const wx = weights(w, W), wy = weights(h, H), mid = new Uint8ClampedArray(W * h * 3), out = new Uint8ClampedArray(W * H * 3);
    for (let y = 0; y < h; y++) for (let x = 0; x < W; x++) {
      const [a, k] = wx[x]; let r = 0, g = 0, b = 0;
      for (let j = 0, p = (y * w + a) * 4; j < k.length; j++, p += 4) { r += k[j] * px[p]; g += k[j] * px[p + 1]; b += k[j] * px[p + 2]; }
      const q = (y * W + x) * 3; mid[q] = clamp(r); mid[q + 1] = clamp(g); mid[q + 2] = clamp(b);
    }
    for (let y = 0; y < H; y++) { const [a, k] = wy[y]; for (let x = 0; x < W; x++) {
      let r = 0, g = 0, b = 0;
      for (let j = 0, p = (a * W + x) * 3; j < k.length; j++, p += W * 3) { r += k[j] * mid[p]; g += k[j] * mid[p + 1]; b += k[j] * mid[p + 2]; }
      const q = (y * W + x) * 3; out[q] = clamp(r); out[q + 1] = clamp(g); out[q + 2] = clamp(b);
    } }
    return out;
  }
  // how: "crop" | "squash" | "pad"; returns 224 x 224 x 3 bytes
  function fit(px, w, h, how, S = 224) {
    if (how === "squash") return resize(px, w, h, S, S);
    const s = S / (how === "crop" ? Math.min(w, h) : Math.max(w, h));
    const W = Math.max(1, Math.round(w * s)), H = Math.max(1, Math.round(h * s)), im = resize(px, w, h, W, H), out = new Uint8ClampedArray(S * S * 3).fill(128);
    const dx = Math.floor(Math.abs(S - W) / 2) * (W > S ? 1 : -1), dy = Math.floor(Math.abs(S - H) / 2) * (H > S ? 1 : -1);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const X = x + dx, Y = y + dy;
      if (X >= 0 && Y >= 0 && X < W && Y < H) for (let c = 0; c < 3; c++) out[(y * S + x) * 3 + c] = im[(Y * W + X) * 3 + c];
    }
    return out;
  }
  globalThis.tasteFit = fit;
  // Draws an <img>, <video> or bitmap and returns its pixels (throws if the page may not read it).
  globalThis.tastePixels = (el) => {
    const w0 = el.naturalWidth || el.videoWidth || el.width, h0 = el.naturalHeight || el.videoHeight || el.height;
    const c = document.createElement("canvas"); c.width = w0; c.height = h0;
    const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(el, 0, 0);
    return { px: g.getImageData(0, 0, w0, h0).data, w: w0, h: h0 };
  };
  globalThis.b64 = { enc: (u8) => { let s = ""; for (let i = 0; i < u8.length; i += 8192) s += String.fromCharCode.apply(null, u8.subarray(i, i + 8192)); return btoa(s); },
    dec: (t) => Uint8Array.from(atob(t), (c) => c.charCodeAt(0)) };
})();
