// Page state, controls and the WebGL voxel view. The decoding itself is in core.js.
{
const { N, V, K } = Core, $ = id => document.getElementById(id);
const TASKS = [['box', 'Box Packing'], ['cloth', 'Cloth'], ['assembly', 'Assembly'], ['pusht', 'Push-T']];
const MODELS = [
  ['honest', 'New C: presence really fades', '2,000 updates. B, plus presence that really fades a particle. The best model so far: sharper, objects follow their particles, and the background is the table. In Assembly, the background still draws part of the arms.'],
  ['honest_block', 'New D: background blocked', '2,000 updates. C, but the background cannot draw above the table at all. That made moves worse: a few large particles each cover several things.'],
  ['table_seed', 'New A: background kept off objects', '2,000 updates. The background may not draw anything above the table. Objects follow their particles, but the background alone shows nothing at this cutoff, so particles draw the table too.'],
  ['table_bounded', 'New B: A, plus opacity stops at the box', '2,000 updates. The background draws the table and particles draw most objects. In Assembly, the background still draws the arms.'],
  ['voxel', 'Voxel loss, all particles on', '2,000 updates. Looks best, but the background draws most moving objects.'],
  ['voxel_learned_seed', 'Voxel loss, learned presence', '2,000 updates. Fewer particles stay on. Whether a particle or the background draws an arm changes from scene to scene.'],
  ['base', 'Old loss, all particles on', '2,000 updates. Dark objects are mostly missing. Faint copies stay behind at this cutoff; try 0.40.'],
  ['4k_learned', 'Old loss, learned presence, longer training', '6,000 updates. The best model with the old loss.'],
];
const TRIES = [
  ['Before: move the gripper, it stays', 'voxel', 'box', 'move', 'The colored tip moves. The dark gripper and arm stay, because the background draws them.'],
  ['New C: the same move, it follows', 'honest', 'box', 'move', 'The gripper moves with its particles, and the table stays complete.'],
  ['New C: move the cloth and arms', 'honest', 'cloth', 'move', 'The hanging cloth and both arms move together. The cloth lying on the table stays, because it counts as background.'],
  ['New C: background alone', 'honest', 'pusht', 'off', 'With every particle off, the empty table is left. This is what the background should be.'],
  ['New C fails: part of this arm stays', 'honest', 'assembly', 'move', 'The orange tip moves, but the background still draws the dark arm.'],
  ['New D fails: the arm splits', 'honest_block', 'pusht', 'move', 'Only part of the arm follows, because large particles centered elsewhere draw the rest.'],
];
const hue = Array.from({ length: K + 1 }, (_, k) => k === K ? [70, 76, 96] : hsl(k * 137.5 % 360, .72, k % 3 === 1 ? .38 : .55));
function hsl(h, s, l) { const f = n => { const k = (n + h / 30) % 12; return Math.round(255 * (l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1)))); }; return [f(0), f(8), f(4)]; }
const fresh = () => ({ d: [0, 0, 0], size: 1, gate: 1, look: [0, 0, 0, 0], from: -1 });

let S = null, task = 'box', model = 'honest', idle = new Set(), picked = new Set(), edits = [], past = [], loading = 0;
let rest = Core.layers(), full = Core.layers(), restKey = '', now = Core.result(), first = Core.result(), object = [], held = [];
const cache = new Map(), decoders = new Map(), patchCache = new Map();

// ---------------- loading ----------------
async function get(path, label) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(path + ' returned ' + res.status);
  if (!res.body) return res.json();
  const reader = res.body.getReader(), parts = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); size += value.length;
    if (label) $('wait').textContent = `${label}: ${(size / 1e6).toFixed(1)} MB`;
  }
  return JSON.parse(await new Blob(parts).text());
}
async function scene(name) {
  if (cache.has(name)) return cache.get(name);
  const s = await get(`data/${name}.json`, 'Loading the scene'), all = Core.floats(s.patches), n = all.length / K;
  s.split = s.loss === 'voxel';
  s.patch = Array.from({ length: K }, (_, k) => all.subarray(k * n, (k + 1) * n));
  s.bg = Core.words(s.background);
  s.R = Core.ints(s.object); s.near = Core.near(s.z, s.R);
  s.v = Core.ints(s.voxels); s.rgb = Core.bytes(s.colors);
  if (cache.size > 5) cache.delete(cache.keys().next().value);
  cache.set(name, s);
  return s;
}
async function open(m, t, then) {
  const id = ++loading;
  model = m; task = t; marks();
  $('wait').hidden = false; $('wait').textContent = 'Loading the scene';
  try {
    const s = await scene(`${m}_${t}`);
    if (id !== loading) return;
    $('wait').textContent = 'Decoding';
    await new Promise(r => setTimeout(r, 30));
    S = s; edits = Array.from({ length: K }, fresh); past = []; restKey = ''; patchCache.clear();
    picked = new Set(s.near.length ? s.near : [best()]);
    $('bg').checked = true;
    compute(); copyResult(now, first); remember();
    if (then) then();
    controls(); paint(); $('wait').hidden = true;
  } catch (e) { if (id === loading) $('wait').textContent = 'Could not load this scene. ' + e.message; }
}
function decoder() {
  const m = S.model;
  if (!decoders.has(m)) decoders.set(m, get(`data/${m}_decoder.json`).then(d => Object.fromEntries(Object.entries(d.weights).map(([k, w]) => [k, Core.halves(w)]))));
  return decoders.get(m).then(W => { S.model === m && (S.W = W); return W; }, e => { decoders.delete(m); throw e; });
}

// ---------------- decoding ----------------
const best = () => S.gate.indexOf(Math.max(...S.gate));
const at = k => ({ z: S.z[k].map((v, i) => v + edits[k].d[i] / 32), size: S.size[k].map(v => Math.min(1 - 1e-4, v * edits[k].size)), gate: S.gate[k] * edits[k].gate });
const lookOf = k => { const e = edits[k], base = S.look[e.from < 0 ? k : e.from]; return base.map((v, i) => v + e.look[i] * S.spread.std[i]); };
function patchOf(k) {
  const e = edits[k];
  if (e.look.every(v => !v)) return S.patch[e.from < 0 ? k : e.from];
  if (!S.W) return S.patch[e.from < 0 ? k : e.from];
  const key = lookOf(k).join(), hit = patchCache.get(k);
  if (hit && hit.key === key) return hit.data;
  const data = Core.patch(lookOf(k), S.W);
  patchCache.set(k, { key, data });
  return data;
}
function put(L, k) { const p = at(k); Core.add(L, k, patchOf(k), p.z, p.size, p.gate, S.split, S.bounded); }
function compute() {
  const others = [...Array(K).keys()].filter(k => !picked.has(k)), key = JSON.stringify(others.map(k => [k, edits[k]])) + !!S.W;
  if (key !== restKey) { Core.clear(rest); others.forEach(k => put(rest, k)); restKey = key; }
  Core.copy(rest, full);
  picked.forEach(k => put(full, k));
  Core.finish(full, S.bg, $('bg').checked, S.split, now, S.honest);
}
function copyResult(a, b) { b.rgb.set(a.rgb); b.sure.set(a.sure); b.who.set(a.who); }
function remember() { const c = +$('cut').value; held = S.R.filter(i => first.sure[i] >= c);
  idle = new Set(Array(K).keys()); for (let i = 0; i < V; i++) if (first.sure[i] >= c && first.who[i] < K) idle.delete(first.who[i]);
  for (let k = 0; k < K; k++) $('p-' + k).className = idle.has(k) ? 'off' : ''; }

let queued = false, need = false;
function refresh(decode = true) {
  need ||= decode;
  if (queued || !S) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; if (need) compute(); need = false; paint(); });
}

// ---------------- WebGL ----------------
const canvas = $('gl'), gl = canvas.getContext('webgl2', { antialias: true, preserveDrawingBuffer: true });
if (!gl) $('wait').textContent = 'This page needs WebGL 2, which this browser does not offer.';
const shader = (type, text) => { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
const program = (v, f) => { const p = gl.createProgram(); gl.attachShader(p, shader(gl.VERTEX_SHADER, v)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, f)); gl.linkProgram(p); return p; };
let cubes, lines, buffers = {};
if (gl) {
  cubes = program(`#version 300 es
  layout(location=0) in vec3 corner; layout(location=1) in vec3 face; layout(location=2) in vec3 cell; layout(location=3) in vec3 color;
  uniform mat4 cam; uniform vec3 aspect; uniform bool ids; flat out vec3 tint;
  void main(){ vec3 p=((cell+corner)/64.-.5)*aspect; gl_Position=cam*vec4(p,1.);
    float light=.80+.20*face.z+.07*face.x-.07*face.y; float n=cell.x+64.*cell.y+4096.*cell.z+1.;
    tint=ids?vec3(mod(n,256.),mod(floor(n/256.),256.),floor(n/65536.))/255.:color*light; }`,
  `#version 300 es
  precision highp float; flat in vec3 tint; out vec4 o; void main(){ o=vec4(tint,1.); }`);
  lines = program(`#version 300 es
  layout(location=0) in vec3 p; uniform mat4 cam; uniform vec3 aspect; void main(){ gl_Position=cam*vec4(p*.5*aspect,1.); }`,
  `#version 300 es
  precision highp float; uniform vec3 ink; out vec4 o; void main(){ o=vec4(ink,1.); }`);
  const mesh = [];
  for (const [a, u, v] of [[0, 1, 2], [1, 2, 0], [2, 0, 1]]) for (const side of [0, 1]) for (const [p, q] of [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]) {
    const c = [0, 0, 0], n = [0, 0, 0]; c[a] = side; c[u] = p; c[v] = q; n[a] = side ? 1 : -1; mesh.push(...c, ...n);
  }
  const cube = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cube); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mesh), gl.STATIC_DRAW);
  for (const side of ['left', 'right']) {
    const vao = gl.createVertexArray(), data = gl.createBuffer();
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, cube);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    gl.bindBuffer(gl.ARRAY_BUFFER, data);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.UNSIGNED_BYTE, false, 6, 0); gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 3, gl.UNSIGNED_BYTE, true, 6, 3); gl.vertexAttribDivisor(3, 1);
    buffers[side] = { vao, data, count: 0 };
  }
  buffers.line = { vao: gl.createVertexArray(), data: gl.createBuffer() };
  gl.bindVertexArray(buffers.line.vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffers.line.data); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
}
const solid = new Uint8Array(V);
function upload(side, colorOf) {  // Only voxels with an empty neighbor can be seen.
  const list = [];
  for (let i = 0; i < V; i++) {
    if (!solid[i]) continue;
    const x = i & 63, y = i >> 6 & 63, z = i >> 12;
    if (x && y && z && x < 63 && y < 63 && z < 63 && solid[i - 1] && solid[i + 1] && solid[i - 64] && solid[i + 64] && solid[i - 4096] && solid[i + 4096]) continue;
    const c = colorOf(i);
    list.push(x, y, z, c[0], c[1], c[2]);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, buffers[side].data); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(list), gl.DYNAMIC_DRAW);
  buffers[side].count = list.length / 6;
}
const tmp = [0, 0, 0], shade = (r, i) => { for (let c = 0; c < 3; c++) tmp[c] = Math.max(0, Math.min(255, r.rgb[3 * i + c] * 255)); return tmp; };
let turn = -.55, tilt = .55, zoom = 1, inputAt = null;
function show(side, r) {
  const c = +$('cut').value;
  for (let i = 0; i < V; i++) solid[i] = r.sure[i] >= c;
  upload(side, $('who').checked ? i => hue[r.who[i] < 0 ? K : r.who[i]] : i => shade(r, i));
}
function showInput() {
  solid.fill(0); inputAt = new Map();
  S.v.forEach((v, j) => { solid[v] = 1; inputAt.set(v, j); });
  const R = new Set(S.R);
  upload('left', i => { const j = 3 * inputAt.get(i), pink = $('who').checked && R.has(i); return pink ? [214, 18, 126] : [S.rgb[j], S.rgb[j + 1], S.rgb[j + 2]]; });
}
function camera(w, h) {
  const a = S.aspect, r = .5 * Math.hypot(...a), s = zoom / r * .98, k = Math.min(w, h * 1.15), sx = s * k / w, sy = s * k / h * 1.0;
  const ct = Math.cos(turn), st = Math.sin(turn), ce = Math.cos(tilt), se = Math.sin(tilt);
  const right = [ct, st, 0], back = [st * ce, -ct * ce, se], up = [-st * se, ct * se, ce];  // z points up
  return new Float32Array([right[0] * sx, up[0] * sy, -back[0] * .4 / r, 0, right[1] * sx, up[1] * sy, -back[1] * .4 / r, 0, right[2] * sx, up[2] * sy, -back[2] * .4 / r, 0, 0, 0, 0, 1]);
}
function boxes() {
  const p = [];
  picked.forEach(k => {
    const { z, size } = at(k), q = (i, b) => z[i] + (b ? 1 : -1) * size[i];
    for (let a = 0; a < 3; a++) for (const b of [0, 1]) for (const c of [0, 1]) for (const e of [0, 1]) { const v = [0, 0, 0]; v[a] = q(a, e); v[(a + 1) % 3] = q((a + 1) % 3, b); v[(a + 2) % 3] = q((a + 2) % 3, c); p.push(...v); }
  });
  return new Float32Array(p);
}
function draw(ids = false) {
  if (!gl || !S) return;
  const ratio = Math.min(2, devicePixelRatio || 1), W = Math.round(canvas.clientWidth * ratio), H = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const half = W >> 1, cam = camera(half, H);
  gl.enable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST);
  gl.clearColor(...(ids ? [0, 0, 0] : [1, 1, 1]), 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.SCISSOR_TEST);
  ['left', 'right'].forEach((side, j) => {
    gl.viewport(j * half, 0, half, H); gl.scissor(j * half, 0, half, H);
    gl.useProgram(cubes); gl.uniformMatrix4fv(gl.getUniformLocation(cubes, 'cam'), false, cam); gl.uniform3fv(gl.getUniformLocation(cubes, 'aspect'), S.aspect); gl.uniform1i(gl.getUniformLocation(cubes, 'ids'), ids);
    gl.bindVertexArray(buffers[side].vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, buffers[side].count);
    if (ids || !$('boxes').checked || !picked.size || (j === 0 && !$('before').checked)) return;
    const data = boxes();
    gl.useProgram(lines); gl.uniformMatrix4fv(gl.getUniformLocation(lines, 'cam'), false, cam); gl.uniform3fv(gl.getUniformLocation(lines, 'aspect'), S.aspect); gl.uniform3f(gl.getUniformLocation(lines, 'ink'), .84, .07, .49);
    gl.bindVertexArray(buffers.line.vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffers.line.data); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); gl.disable(gl.DEPTH_TEST); gl.drawArrays(gl.LINES, 0, data.length / 3); gl.enable(gl.DEPTH_TEST);
  });
  if (!ids) { gl.disable(gl.SCISSOR_TEST); gl.enable(gl.SCISSOR_TEST); gl.scissor(half, 0, Math.max(1, ratio | 0), H); gl.clearColor(.76, .8, .93, 1); gl.clear(gl.COLOR_BUFFER_BIT); gl.disable(gl.SCISSOR_TEST); }
}

// ---------------- what is on screen ----------------
function paint() {
  if (!gl || !S) return;
  show('right', now);
  if ($('before').checked) show('left', first); else showInput();
  $('t1').textContent = $('before').checked ? 'Reconstruction, unedited' : 'Input';
  $('t2').textContent = edits.some(changed) || !$('bg').checked ? 'Reconstruction, edited' : 'Reconstruction';
  draw(); facts(); canvas.dataset.paints = 1 + +(canvas.dataset.paints || 0);
}
const changed = e => e.d.some(Boolean) || e.size !== 1 || e.gate !== 1 || e.from >= 0 || e.look.some(Boolean);
function facts() {
  const c = +$('cut').value, part = S.part === 'gripper' ? 'gripper' : 'object';
  let stay = 0, back = 0, moved = 0;
  // After a move, skip voxels that the object, shifted by the same amount, should still cover.
  const d = edits[S.near.find(k => edits[k].d.some(Boolean)) ?? 0].d.map(Math.round), step = d[0] + 64 * d[1] + 4096 * d[2], old = new Set(held);
  const covered = i => { const x = (i & 63) - d[0], y = (i >> 6 & 63) - d[1], z = (i >> 12) - d[2]; return Math.min(x, y, z) >= 0 && Math.max(x, y, z) < 64 && old.has(i - step); };
  const left = d.some(Boolean) ? held.filter(i => !covered(i)) : held;
  left.forEach(i => { if (now.sure[i] >= c) { stay++; back += now.who[i] === K; } });
  for (let i = 0; i < V; i++) {
    const a = first.sure[i] >= c, b = now.sure[i] >= c;
    moved += a !== b || a && b && Math.max(Math.abs(first.rgb[3 * i] - now.rgb[3 * i]), Math.abs(first.rgb[3 * i + 1] - now.rgb[3 * i + 1]), Math.abs(first.rgb[3 * i + 2] - now.rgb[3 * i + 2])) > .1;
  }
  const share = v => left.length ? Math.round(100 * v / left.length) + '%' : '–';
  $('f1').textContent = share(stay); $('f2').textContent = share(back); $('f3').textContent = moved.toLocaleString();
  $('f1t').textContent = d.some(Boolean) ? `of the ${left.length.toLocaleString()} voxels the ${part} should have left are still drawn` : `of the ${left.length.toLocaleString()} reconstructed ${part} voxels are drawn`;
}

// ---------------- controls ----------------
const SLIDERS = [['x', 'Position x', -40, 40, .5], ['y', 'Position y', -40, 40, .5], ['z', 'Position z', -40, 40, .5], ['size', 'Size', .2, 3, .05], ['gate', 'Presence', 0, 1, .01],
  ...[0, 1, 2, 3].map(i => ['a' + i, 'Look ' + (i + 1), -4, 4, .1])];
const read = (e, id) => id === 'size' || id === 'gate' ? e[id] : id[0] === 'a' ? e.look[+id[1]] : e.d['xyz'.indexOf(id)];
const write = (e, id, v) => { if (id === 'size' || id === 'gate') e[id] = v; else if (id[0] === 'a') e.look[+id[1]] = v; else e.d['xyz'.indexOf(id)] = v; };
$('sliders').innerHTML = SLIDERS.map(([id, label, lo, hi, step]) => `<div class="s"><label for="s-${id}">${label}</label><input type="range" id="s-${id}" min="${lo}" max="${hi}" step="${step}" value="${id === 'size' || id === 'gate' ? 1 : 0}"><output id="o-${id}"></output></div>`).join('') + '<p class="note" id="unit"></p>';
$('tasks').innerHTML = TASKS.map(([id, name]) => `<button id="task-${id}">${name}</button>`).join('');
$('model').innerHTML = MODELS.map(([id, name]) => `<option value="${id}">${name}</option>`).join('');
$('chips').innerHTML = hue.slice(0, K).map((c, k) => `<button id="p-${k}" style="--c:rgb(${c})">${k}</button>`).join('');
$('tries').innerHTML = TRIES.map((t, i) => `<button id="try-${i}">${t[0]}</button>`).join('');

function save() { past.push(JSON.stringify({ edits, picked: [...picked], bg: $('bg').checked })); if (past.length > 60) past.shift(); }
function marks() {
  TASKS.forEach(([id]) => $('task-' + id).setAttribute('aria-pressed', id === task));
  $('model').value = model; $('about').textContent = MODELS.find(m => m[0] === model)[2];
}
function controls() {
  const list = [...picked], k = list[0], e = list.length ? edits[k] : fresh();
  for (let i = 0; i < K; i++) { const b = $('p-' + i); b.setAttribute('aria-pressed', picked.has(i)); b.title = `Particle ${i}, presence ${S.gate[i].toFixed(2)}`; }
  $('picked').textContent = !list.length ? 'Nothing selected. Pick a number or click a voxel on the right.' : list.length === 1
    ? `Particle ${k} at x ${((at(k).z[0] + 1) * 32 - .5).toFixed(1)}, y ${((at(k).z[1] + 1) * 32 - .5).toFixed(1)}, z ${((at(k).z[2] + 1) * 32 - .5).toFixed(1)}. Presence latent ${at(k).gate.toFixed(2)}.`
    : `${list.length} particles selected. Crossed-out numbers draw nothing visible in the unedited scene.`;
  SLIDERS.forEach(([id]) => { const v = read(e, id); $('s-' + id).value = v; $('s-' + id).disabled = !list.length; label(id, v); });
  $('from').innerHTML = '<option value="-1">Its own (no change)</option>' + S.gate.map((g, i) => `<option value="${i}">Particle ${i}</option>`).join('');
  $('from').value = e.from; $('from').disabled = !list.length; $('undo').disabled = !past.length;
  $('unit').textContent = 'Position is in voxels, size and presence multiply the encoded value, and looks 1 to 4 are the four appearance latents, shifted in standard deviations.';
}
function label(id, v) {
  const k = [...picked][0], one = picked.size === 1;
  $('o-' + id).textContent = id === 'size' ? '× ' + v.toFixed(2) : id === 'gate' ? '× ' + v.toFixed(2) : id[0] === 'a' ? (one ? lookOf(k)[+id[1]].toFixed(2) : (v > 0 ? '+' : '') + v.toFixed(1) + ' sd') : (v > 0 ? '+' : '') + v.toFixed(1);
}
function choose(set) { picked = new Set(set); controls(); refresh(); }
function change(id, v) {
  picked.forEach(k => write(edits[k], id, v)); label(id, v);
  if (id[0] === 'a' && v && !S.W) { const s = S; $('say').textContent = 'Loading the appearance decoder (about 3 MB)'; decoder().then(() => { if (s === S) { $('say').textContent = ''; refresh(); } }, () => $('say').textContent = 'The appearance decoder did not load. Move the slider to try again.'); }
  refresh();
}
SLIDERS.forEach(([id]) => { const s = $('s-' + id); let fresh = true; s.addEventListener('input', () => { if (!S) return; if (fresh) { save(); fresh = false; $('undo').disabled = false; } change(id, +s.value); }); s.addEventListener('change', () => { fresh = true; if (S) controls(); }); });
$('from').addEventListener('change', () => { save(); picked.forEach(k => { edits[k].from = +$('from').value; edits[k].look = [0, 0, 0, 0]; }); controls(); refresh(); });
for (let k = 0; k < K; k++) $('p-' + k).addEventListener('click', e => { if (!S) return; const set = new Set(picked); set.has(k) ? set.delete(k) : set.add(k); choose(set); });
$('near').addEventListener('click', () => { if (!S) return; choose(S.near); if (!S.near.length) $('picked').textContent = 'No particle is within 2 voxels of the object in this scene.'; });
$('all').addEventListener('click', () => S && choose(Array(K).keys())); $('none').addEventListener('click', () => S && choose([]));
$('reset').addEventListener('click', () => { if (!S) return; save(); edits = Array.from({ length: K }, fresh); $('bg').checked = true; $('say').textContent = ''; controls(); refresh(); });
$('undo').addEventListener('click', () => { if (!past.length) return; const p = JSON.parse(past.pop()); edits = p.edits; picked = new Set(p.picked); $('bg').checked = p.bg; controls(); refresh(); });
TASKS.forEach(([id]) => $('task-' + id).addEventListener('click', () => { $('say').textContent = ''; open(model, id); }));
$('model').addEventListener('change', () => { $('say').textContent = ''; open($('model').value, task); });
$('bg').addEventListener('change', () => refresh()); $('who').addEventListener('change', () => refresh(false)); $('boxes').addEventListener('change', () => draw()); $('before').addEventListener('change', () => refresh(false));
$('cut').addEventListener('input', () => { $('cuto').textContent = (+$('cut').value).toFixed(2); if (S) { remember(); refresh(false); } });
function attempt(i) {
  const [, m, t, act, text] = TRIES[i];
  open(m, t, () => {
    if (act === 'move') picked.forEach(k => edits[k].d = [...S.move]);
    if (act === 'off') { picked = new Set(Array(K).keys()); edits.forEach(e => e.gate = 0); }
    if (act === 'nobg') $('bg').checked = false;
    if (act === 'look') {  // The nearby particle that draws most, given the look of the largest particle elsewhere.
      const count = new Array(K + 1).fill(0), c = +$('cut').value; for (let v = 0; v < V; v++) if (first.sure[v] >= c && first.who[v] >= 0) count[first.who[v]]++;
      const order = [...Array(K).keys()].sort((a, b) => count[b] - count[a]), k = order.find(k => S.near.includes(k)) ?? order[0];
      picked = new Set([k]); edits[k].from = order.find(j => !S.near.includes(j) && j !== k);
    }
    compute(); $('say').textContent = text;
  });
}
TRIES.forEach((_, i) => $('try-' + i).addEventListener('click', () => attempt(i)));

// ---------------- pointer and keys ----------------
const points = new Map();
let far = 0, travel = 0;
const spread = () => { const [a, b] = [...points.values()]; return Math.hypot(a.x - b.x, a.y - b.y); };
canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); points.set(e.pointerId, { x: e.clientX, y: e.clientY }); travel = 0; if (points.size === 2) far = spread(); });
canvas.addEventListener('pointermove', e => {
  const p = points.get(e.pointerId); if (!p) return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y; p.x = e.clientX; p.y = e.clientY; travel += Math.abs(dx) + Math.abs(dy);
  if (points.size === 2) { const f = spread(); zoom = Math.max(.6, Math.min(8, zoom * f / (far || f))); far = f; }
  else { turn -= dx * .008; tilt = Math.max(-1.5, Math.min(1.5, tilt + dy * .008)); }
  draw();
});
for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, e => { const one = points.size === 1; points.delete(e.pointerId); if (type === 'pointerup' && one && travel < 5) pick(e); });
canvas.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(.6, Math.min(8, zoom * Math.exp(-e.deltaY * .0015))); draw(); }, { passive: false });
function pick(e) {
  if (!S) return;
  const r = canvas.getBoundingClientRect(), px = new Uint8Array(4), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
  if (x < .5) return;
  draw(true); gl.readPixels(Math.floor(x * canvas.width), Math.floor((1 - y) * canvas.height), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); draw();
  const v = px[0] + 256 * px[1] + 65536 * px[2] - 1;
  if (v < 0) return;
  const k = now.who[v];
  if (k === K || k < 0) { $('say').textContent = 'The background draws that voxel, so no particle controls it.'; return; }
  $('say').textContent = `Particle ${k} draws that voxel.`;
  choose(e.shiftKey ? new Set([...picked, k]) : [k]);
}
canvas.addEventListener('keydown', e => {
  const move = { ArrowLeft: ['x', -1], ArrowRight: ['x', 1], ArrowUp: ['y', 1], ArrowDown: ['y', -1], PageUp: ['z', 1], PageDown: ['z', -1] }[e.key];
  if (!move || !S || !picked.size) return;
  e.preventDefault(); save();
  picked.forEach(k => write(edits[k], move[0], Math.max(-40, Math.min(40, read(edits[k], move[0]) + move[1]))));
  controls(); refresh();
});
const watch = new ResizeObserver(() => draw()); watch.observe(canvas);

// A republish reloads the page: come back to the same scene and edits.
const back = d => {
  if (d && d.model && MODELS.some(m => m[0] === d.model)) open(d.model, d.task, () => { edits = d.edits; picked = new Set(d.picked); $('bg').checked = d.bg; compute(); if (edits.some(e => e.look.some(Boolean))) decoder().then(() => refresh()); });
  else if (/^#example-\d$/.test(location.hash)) attempt(+location.hash.slice(9) - 1); else attempt(0);
};
window.claude?.hot?.snapshot(() => S && ({ model, task, edits, picked: [...picked], bg: $('bg').checked }));
if (gl) window.claude?.hot?.ready ? window.claude.hot.ready(back) : back(window.claude?.hot?.data);
}
