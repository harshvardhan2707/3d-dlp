// Browser code against PyTorch, for every scene: node check.js SITE_DIR LEAK_DIR MODEL
const fs = require('fs'), C = require('./core.js');
const [site, leak, model] = process.argv.slice(2), read = p => JSON.parse(fs.readFileSync(p));
const D = read(`${site}/data/${model}_decoder.json`), W = Object.fromEntries(Object.entries(D.weights).map(([k, v]) => [k, C.halves(v)]));
let bad = 0;
for (const task of ['box', 'cloth', 'assembly', 'pusht']) {
  const s = read(`${site}/data/${model}_${task}.json`), e = read(`${leak}/check_${model}_${task}.json`), split = s.loss === 'voxel';
  const all = C.floats(s.patches), n = all.length / C.K, bg = C.words(s.background), saved = k => all.subarray(k * n, (k + 1) * n);
  let gap = 0, t0 = Date.now();
  for (let k = 0; k < 3; k++) C.patch(s.look[k], W).forEach((v, i) => gap = Math.max(gap, Math.abs(v - saved(k)[i])));
  const patchMs = (Date.now() - t0) / 3;
  const run = (q, patches, show = true) => { const L = C.layers(); for (let k = 0; k < C.K; k++) C.add(L, k, patches(k), q.z[k], q.size[k], q.gate[k], split, s.bounded); return C.finish(L, bg, show, split, C.result(), s.honest); };
  const cmp = (got, rec, sure) => {
    let m = 0, worst = 0, flips = 0;
    for (let i = 0; i < C.V; i++) {
      for (let c = 0; c < 3; c++) { const d = Math.abs(got.rgb[3 * i + c] - rec[c * C.V + i]); m += d / 3 / C.V; worst = Math.max(worst, d); }
      flips += (got.sure[i] >= .25) !== (sure[i] >= .25);
    }
    return { mean: +m.toExponential(1), worst: +worst.toFixed(4), flips };
  };
  t0 = Date.now();
  const plain = run(s, saved), ms = (Date.now() - t0) / C.K;
  const a = cmp(plain, C.floats(e.base), C.floats(e.base_sure));
  const moved = e.look.map((l, k) => l.some((v, i) => v !== s.look[k][i]));
  const b = cmp(run(e, k => moved[k] ? C.patch(e.look[k], W) : saved(k)), C.floats(e.rec), C.floats(e.sure));
  // How much does a presence of 0.5 or 0.05 fade the main particle, compared with 0?
  const k = s.near[0] ?? 0, hits = r => r.sure.map(v => v >= .25), h0 = hits(plain);
  const fade = [.5, .05, 0].map(v => { const h = hits(run({ ...s, gate: s.gate.map((g, i) => i === k ? g * v : g) }, saved)); let c = 0; h.forEach((x, i) => c += x !== h0[i]); return c; });
  const ok = gap < .02 && a.worst < .001 && b.worst < .02 && a.flips < 5 && b.flips < 20;
  bad += !ok;
  console.log(ok ? 'ok  ' : 'BAD ', model, task, 'patch', gap.toFixed(4), 'unedited', JSON.stringify(a), 'edited', JSON.stringify(b), `patch ${patchMs.toFixed(0)}ms paste ${ms.toFixed(0)}ms`, 'voxels changed at presence .5/.05/0:', fade.join('/'));
}
process.exit(bad ? 1 : 0);
