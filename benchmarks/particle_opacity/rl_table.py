"""Does "above the fullest height level + 3" find the table in RLBench? No model, input frames only."""
import json
import torch
from collections import defaultdict
from shared import presence, root
from losses import above_table
run = presence('dense', 'learned', 'rlbench')
ds = run.dataset()
rows, prof = defaultdict(list), defaultdict(lambda: 0)
for i in range(0, 4000, 10):
    x, mask, meta = ds.batch([i], 'cuda')
    occ = x.abs().sum(1) > 0
    lev = occ.sum((2, 3))[0]
    up = above_table(x)[0, 0, :, 0, 0]
    t = ds.keys[i][0]
    rows[t].append((int(lev.argmax()), float((occ[0]*up[:, None, None]).sum()/occ.sum()), float(lev.max()/lev.sum()), int(occ.sum())))
    prof[t] = prof[t]+lev.float().cpu()
for t, r in rows.items():
    r = torch.tensor(r)
    print(t, 'n', len(r), 'table level min/median/max', r[:, 0].min().item(), r[:, 0].median().item(), r[:, 0].max().item(), 'share above %.3f' % r[:, 1].mean(), 'share in table level %.3f' % r[:, 2].mean(), 'voxels %.0f' % r[:, 3].mean())
    print('   voxels per level', [int(v) for v in prof[t]/len(r)])
