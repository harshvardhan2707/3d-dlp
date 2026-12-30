// Left-behind share of each demo scene at two cutoffs, to pick honest examples: node moves.js SITE_DIR MODEL...
const fs = require('fs'), C = require('./core.js'), site = process.argv[2];
for (const m of process.argv.slice(3)) for (const t of ['box', 'cloth', 'assembly', 'pusht']) {
  const s = JSON.parse(fs.readFileSync(`${site}/data/${m}_${t}.json`)), all = C.floats(s.patches), n = all.length / 24, split = s.loss === 'voxel', bg = C.words(s.background), R = C.ints(s.object), d = s.move;
  const run = z => { const L = C.layers(); for (let k = 0; k < 24; k++) C.add(L, k, all.subarray(k * n, k * n + n), z[k], s.size[k], s.gate[k], split, s.bounded); return C.finish(L, bg, true, split, C.result(), s.honest); };
  s.near = C.near(s.z, R);
  const a = run(s.z), b = run(s.z.map((z, k) => s.near.includes(k) ? z.map((v, i) => v + d[i] / 32) : z)), step = d[0] + 64 * d[1] + 4096 * d[2];
  console.log(m, t, 'near', s.near.length, [.25, .4].map(c => { const held = [...R].filter(i => a.sure[i] >= c), set = new Set(held), left = held.filter(i => !set.has(i - step)); return `cut ${c}: found ${held.length}/${R.length}, left behind ${left.filter(i => b.sure[i] >= c).length}/${left.length}`; }).join('  '));
}
