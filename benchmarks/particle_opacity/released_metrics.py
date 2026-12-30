"""PSNR and IoU exactly as the released 3D-DLP code computes them, for the original and for our models.

usage: [EDIT_DATA=rlbench] released_metrics.py RUN...

compute_masked_color_psnr and compute_occupancy_iou come unchanged from eval/eval_vox.py of release c1e90ab (occupied = RGB norm > 0.1).
raw    the RGB grid of the network. For the original this is its output. Our models also predict occupancy, so raw ignores what they leave empty.
final  what is really shown: voxels below the model's display cutoff become empty (black)
soft   our color times our occupancy, without any cutoff
"""
import json
import os
import sys

import numpy as np
import torch

names = sys.argv[1:]
sys.argv = sys.argv[:1]
import edit
from edit import load, root, volume
from eval.eval_vox import compute_masked_color_psnr, compute_occupancy_iou
import eval.eval_vox as released

assert 'runs/gs_ref/source/dense' in released.__file__, released.__file__
RL = os.environ.get('EDIT_DATA') == 'rlbench'
frames = [f for f in edit.data if not f['example'] and (not RL or f['task'] in ('push_buttons', 'close_jar'))]  # Held-out episodes only.
out = root/'runs/particle_opacity4k'/('released_metrics_rl' if RL else 'released_metrics')
out.mkdir(exist_ok=True)


@torch.inference_mode()
def main(name):
    net, now, path, cut, loss = load(name)
    f = frames[0]
    net(volume(f['v'], f['color']), meta=f['meta'], deterministic=True)
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model'], strict=True)
    rows = []
    for f in frames:
        torch.manual_seed(42)
        x = volume(f['v'], f['color'])
        rec = net(x, meta=f['meta'], deterministic=True)['rec_rgb'].float()
        sure = now['occ'] if loss == 'voxel' else rec.norm(dim=1, keepdim=True)
        kinds = dict(raw=rec, final=rec*(sure >= cut))
        if loss == 'voxel':
            kinds['soft'] = rec*sure
        r = dict(task=f['task'])
        for k, y in kinds.items():
            r[f'psnr_{k}'] = compute_masked_color_psnr(x[0], y[0])
            r[f'iou_{k}'] = compute_occupancy_iou(x[0], y[0])
        rows.append(r)
    mean = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0] if k != 'task'}
    tasks = {t: {k: round(float(np.mean([r[k] for r in rows if r['task'] == t])), 3) for k in mean} for t in sorted({r['task'] for r in rows})}
    (out/f'{name}.json').write_text(json.dumps(dict(name=name, loss=loss, cut=cut, frames=len(rows), mean=mean, tasks=tasks, rows=rows)))
    print('RESULT', name, 'loss', loss, 'cut', cut, 'frames', len(rows), mean, flush=True)


for n in names:
    main(n)
