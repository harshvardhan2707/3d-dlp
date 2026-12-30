// The model's own decoding steps, in plain JavaScript: patch decoder, pasting and blending.
// A flat voxel index is x + 64*y + 4096*z. Matches decode_all() in the frozen PyTorch source.
const Core = (() => {
  const N = 64, V = N ** 3, P = 8, K = 24;

  const bytes = s => Uint8Array.from(typeof atob === 'function' ? atob(s) : Buffer.from(s, 'base64').toString('latin1'), c => c.charCodeAt(0));
  const floats = s => new Float32Array(bytes(s).buffer);
  const words = s => new Uint16Array(bytes(s).buffer);
  const ints = s => new Int32Array(bytes(s).buffer);
  function halves(s) {  // float16 -> float32
    const h = new Uint16Array(bytes(s).buffer), out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const e = h[i] >> 10 & 31, f = h[i] & 1023, sign = h[i] & 32768 ? -1 : 1;
      out[i] = sign * (e ? 2 ** (e - 15) * (1 + f / 1024) : 2 ** -14 * f / 1024);
    }
    return out;
  }

  // ---- appearance latent -> 8x8x8 patch ----
  function gelu(a) {
    for (let i = 0; i < a.length; i++) {
      const x = a[i], u = Math.abs(x) / Math.SQRT2, t = 1 / (1 + .3275911 * u);
      const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-u * u);
      a[i] = x * .5 * (1 + (x < 0 ? -erf : erf));
    }
    return a;
  }
  function linear(x, w, b) {
    const out = new Float32Array(b.length), n = x.length;
    for (let i = 0; i < b.length; i++) {
      let s = b[i];
      for (let j = 0; j < n; j++) s += w[i * n + j] * x[j];
      out[i] = s;
    }
    return out;
  }
  function conv(x, n, w, b) {  // 3x3x3, edge values repeated
    const cout = b.length, cin = w.length / cout / 27, vol = n ** 3, out = new Float32Array(cout * vol), m = n + 2, pad = new Float32Array(m ** 3);
    for (let o = 0; o < cout; o++) out.fill(b[o], o * vol, (o + 1) * vol);
    const at = i => Math.min(n - 1, Math.max(0, i - 1));
    for (let c = 0; c < cin; c++) {
      for (let z = 0, p = 0; z < m; z++) for (let y = 0; y < m; y++) for (let q = 0; q < m; q++) pad[p++] = x[c * vol + (at(z) * n + at(y)) * n + at(q)];
      for (let o = 0; o < cout; o++) {
        const base = (o * cin + c) * 27, dst = o * vol;
        for (let k = 0; k < 27; k += 3) {
          const g = w[base + k], h = w[base + k + 1], f = w[base + k + 2], shift = (Math.floor(k / 9) * m + k / 3 % 3) * m;
          for (let z = 0, i = dst; z < n; z++) for (let y = 0; y < n; y++) {
            let s = (z * m + y) * m + shift;
            for (let q = 0; q < n; q++, s++) out[i++] += g * pad[s] + h * pad[s + 1] + f * pad[s + 2];
          }
        }
      }
    }
    return out;
  }
  function norm(x, w, b) {  // GroupNorm with 4 groups
    const c = w.length, vol = x.length / c, size = c / 4 * vol;
    for (let g = 0; g < 4; g++) {
      let mean = 0, sq = 0;
      for (let i = g * size; i < (g + 1) * size; i++) mean += x[i];
      mean /= size;
      for (let i = g * size; i < (g + 1) * size; i++) sq += (x[i] - mean) ** 2;
      const inv = 1 / Math.sqrt(sq / size + 1e-5);
      for (let i = g * size; i < (g + 1) * size; i++) { const k = Math.floor(i / vol); x[i] = (x[i] - mean) * inv * w[k] + b[k]; }
    }
    return x;
  }
  function double(x, n) {
    const c = x.length / n ** 3, m = 2 * n, out = new Float32Array(c * m ** 3);
    for (let k = 0, p = 0; k < c; k++) for (let z = 0; z < m; z++) for (let y = 0; y < m; y++) for (let q = 0; q < m; q++)
      out[p++] = x[((k * n + (z >> 1)) * n + (y >> 1)) * n + (q >> 1)];
    return out;
  }
  function patch(look, W) {
    const layer = (name, x, n) => conv(x, n, W[name + '.weight'], W[name + '.bias']);
    const block = (name, x, n) => gelu(norm(layer(name + '.conv', x, n), W[name + '.norm.weight'], W[name + '.norm.bias']));
    let x = gelu(linear(look, W['from_latent_lin.0.weight'], W['from_latent_lin.0.bias']));
    x = linear(x, W['from_latent_lin.2.weight'], W['from_latent_lin.2.bias']);
    x = layer('cnn.conv_in', x, 4);
    x = block('cnn.up.1.block.1', block('cnn.up.1.block.0', x, 4), 4);
    x = layer('cnn.up.1.upsample.conv', double(x, 4), 8);
    x = block('cnn.up.0.block.1', block('cnn.up.0.block.0', x, 8), 8);
    return layer('cnn.conv_out', x, 8);
  }

  // ---- patch -> 64^3 grid ----
  function axis(pos, size) {
    const low = new Int32Array(N), frac = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const g = (2 * i + 1) / N - 1, u = Math.min(P - 1, Math.max(0, (((g - pos) / (size + 1e-9) + 1) * P - 1) / 2));
      low[i] = Math.min(P - 2, Math.floor(u));
      frac[i] = u - low[i];
    }
    return [low, frac];
  }
  const line = new Float32Array(P * P * N), plane = new Float32Array(P * N * N);
  function paste(src, c, z, size, out) {  // one channel, raw decoder values
    const [xl, xf] = axis(z[0], size[0]), [yl, yf] = axis(z[1], size[1]), [zl, zf] = axis(z[2], size[2]);
    let p = 0;
    for (let a = 0; a < P * P; a++) for (let x = 0, s = c * 512 + a * P; x < N; x++) { const i = s + xl[x]; line[p++] = src[i] + (src[i + 1] - src[i]) * xf[x]; }
    p = 0;
    for (let a = 0; a < P; a++) for (let y = 0; y < N; y++) for (let x = 0, i = (a * P + yl[y]) * N, f = yf[y]; x < N; x++, i++) plane[p++] = line[i] + (line[i + N] - line[i]) * f;
    p = 0;
    for (let k = 0; k < N; k++) for (let i = zl[k] * N * N, e = i + N * N, f = zf[k]; i < e; i++) out[p++] = plane[i] + (plane[i + N * N] - plane[i]) * f;
    return out;
  }

  // ---- blending ----
  const layers = () => ({ a: new Float32Array(V), r: new Float32Array(V), g: new Float32Array(V), b: new Float32Array(V), o: new Float32Array(V), top: new Float32Array(V), who: new Int8Array(V).fill(-1) });
  function clear(L) { for (const k in L) L[k].fill(k === 'who' ? -1 : 0); return L; }
  function copy(from, to) { for (const k in from) to[k].set(from[k]); return to; }
  const raw = Array.from({ length: 5 }, () => new Float32Array(V));
  const steps = 512, table = Float32Array.from({ length: 40 * steps + 2 }, (_, i) => 1 / (1 + Math.exp(20 - i / steps)));
  function sigmoid(a) {
    for (let i = 0; i < V; i++) {
      const x = Math.min(39.999, Math.max(0, a[i] + 20)) * steps, j = x | 0;
      a[i] = table[j] + (table[j + 1] - table[j]) * (x - j);
    }
  }
  function cover(pos, size) {  // 1 inside the box, fading to 0 within half a patch cell outside it
    return Float32Array.from({ length: N }, (_, i) => {
      const u = ((((2 * i + 1) / N - 1 - pos) / (size + 1e-9) + 1) * P - 1) / 2;
      return Math.max(0, Math.min(1, u + 1, P - u));
    });
  }
  function near(z, object, reach = 2) {  // Particles centered within `reach` voxels of the object, whatever their presence
    return z.map((p, k) => k).filter(k => {
      const [a, b, c] = z[k].map(v => (v + 1) * 32 - .5);
      return object.some(i => ((i & 63) - a) ** 2 + ((i >> 6 & 63) - b) ** 2 + ((i >> 12) - c) ** 2 <= reach * reach);
    });
  }
  function add(L, k, src, z, size, gate, split, bounded) {  // alpha-weighted sums over slots
    if (gate <= 0) return;
    const n = split ? 5 : 4;
    for (let c = 0; c < n; c++) sigmoid(paste(src, c, z, size, raw[c]));
    const [A, R, G, B, O] = raw;
    if (bounded) {
      const [X, Y, Z] = [0, 1, 2].map(i => cover(z[i], size[i]));
      for (let c = 0, i = 0; c < N; c++) for (let b = 0; b < N; b++) for (let a = 0, f = Z[c] * Y[b]; a < N; a++) A[i++] *= f * X[a];
    }
    for (let i = 0; i < V; i++) {
      const a = Math.min(1, gate * A[i]), r = R[i], g = G[i], b = B[i];
      const seen = a * (split ? O[i] : Math.sqrt(r * r + g * g + b * b));
      L.a[i] += a; L.r[i] += a * r; L.g[i] += a * g; L.b[i] += a * b; L.o[i] += seen;
      if (seen > L.top[i]) { L.top[i] = seen; L.who[i] = k; }
    }
  }
  // who: the slot that adds the most, or 24 where the background adds more than all slots together.
  function finish(L, bg, showBg, split, out, honest) {
    for (let i = 0; i < V; i++) {
      const s = L.a[i], w = honest ? 1 / Math.max(1, s) : 1 / (s + 1e-6), c = showBg ? 1 - Math.min(1, s) : 0;
      const br = bg[V + i] / 65535, bgG = bg[2 * V + i] / 65535, bb = bg[3 * V + i] / 65535;
      const r = L.r[i] * w + c * br, g = L.g[i] * w + c * bgG, b = L.b[i] * w + c * bb;
      const back = c * (split ? bg[i] / 65535 : Math.sqrt(br * br + bgG * bgG + bb * bb));
      out.rgb[3 * i] = r; out.rgb[3 * i + 1] = g; out.rgb[3 * i + 2] = b;
      out.sure[i] = split ? L.o[i] * w + back : Math.sqrt(r * r + g * g + b * b);
      out.who[i] = back > L.o[i] * w ? K : L.who[i];
    }
    return out;
  }
  const result = () => ({ rgb: new Float32Array(3 * V), sure: new Float32Array(V), who: new Int8Array(V) });
  return { N, V, K, bytes, words, floats, ints, halves, patch, layers, clear, copy, add, near, finish, result };
})();
if (typeof module !== 'undefined') module.exports = Core;
