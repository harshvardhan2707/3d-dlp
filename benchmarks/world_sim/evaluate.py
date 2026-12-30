"""Open-loop rollouts on held-out Box episodes: where do the box and the arms end up?

usage: evaluate.py NAME DYNAMICS.pth [--episodes N ...] [--starts 6] [--steps 30] [--sheet]

From each start the model sees 8 true latents, then only the recorded actions, and feeds back its own predictions.
Compared with: nothing moves (the last true latent repeated), and the same model with the last action held.
Everything is measured between decoded grids: the prediction's against the true latent's, with the same decoder.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'3d-world-simulator'))
from datasets.latent_seq import n_frames, read_dense_z
from models.class_seeds import class_masks
from models.world_model import WorldModel

p = argparse.ArgumentParser()
p.add_argument('name')
p.add_argument('dynamics')
p.add_argument('--latents', default='runs/world_sim/latents/val')
p.add_argument('--episodes', type=int, nargs='*')
p.add_argument('--starts', type=int, default=6)
p.add_argument('--steps', type=int, default=30)
p.add_argument('--batch', type=int, default=6)
p.add_argument('--sheet', action='store_true')
a = p.parse_args()
out = root/'runs/world_sim/eval'
out.mkdir(parents=True, exist_ok=True)
folder = root/'runs/world_sim/tasks'/a.name  # The layout WorldModel expects.
folder.mkdir(parents=True, exist_ok=True)
for link, target in (('vae.pth', root/'runs/world_sim/released/vae.pth'), ('task.json', root/'runs/world_sim/released/task.json'), ('dynamics.pth', (root/a.dynamics).resolve())):
    (folder/link).unlink(missing_ok=True)
    (folder/link).symlink_to(target)
wm = WorldModel(folder, background=False, arms=False)
H = wm.n_hist
SHOW = [s for s in (1, 5, 10, 20, 30, 50) if s <= a.steps]
cell = wm.vsize.cpu().numpy()*100  # cm


@torch.inference_mode()
def rollout(z, act):
    """z [B, H, ...] true history, act [B, H+steps, 14] normalized -> [B, steps, ...]"""
    out, hist = [], z
    noise = torch.tensor([[wm.hist_noise]*H+[1.]], device='cuda').expand(len(z), -1)
    for s in range(a.steps):
        x = torch.cat([hist, torch.randn_like(hist[:, :1])], 1)
        with torch.autocast('cuda', dtype=torch.float16):
            q = wm.dyn(x, act[:, s:s+H+1].permute(1, 0, 2), noise_std=noise, future_only=True)[:, -1:].float()
        out.append(q)
        hist = torch.cat([hist[:, 1:], q], 1)
    return torch.cat(out, 1)


@torch.inference_mode()
def cells(z):
    """Object and robot voxels of one latent at the finest decoder level, [2, z, y, x] bool."""
    o = wm.decode_cells(z)
    c = class_masks(o['scene_occ_2'].float(), o['tac_occ_2'].float(), o['signal_2'].float(), cloth_dilate=0)
    c = list(c.values()) if isinstance(c, dict) else list(c)
    return torch.stack([c[0].reshape(c[0].shape[-3:]), c[1].reshape(c[1].shape[-3:])]) > 0


def center(m):
    i = m.nonzero().float()
    return None if len(i) < 20 else i.mean(0).flip(0).cpu().numpy()*cell  # x, y, z in cm


files = sorted((root/a.latents).glob('episode_*_latents.h5'), key=lambda f: int(f.stem.split('_')[1]))
if a.episodes:
    files = [f for f in files if int(f.stem.split('_')[1]) in a.episodes]
rows, clock, frames = [], 0., 0
for f in files:
    ep = int(f.stem.split('_')[1])
    with h5py.File(f) as h:
        starts = np.linspace(0, n_frames(h)-H-a.steps, a.starts).astype(int)
        seqs = torch.from_numpy(np.stack([read_dense_z(h, range(s, s+H+a.steps)) for s in starts])).cuda()
        acts = np.stack([h['action'][s:s+H+a.steps] for s in starts])
    act = torch.from_numpy(wm.norm_action(acts)).cuda()
    held = act.clone()
    held[:, H:] = act[:, H-1:H]
    runs = {}
    for kind, A in (('model', act), ('held', held)):
        torch.manual_seed(0)
        torch.cuda.synchronize()
        t = time.time()
        runs[kind] = torch.cat([rollout(seqs[i:i+a.batch, :H], A[i:i+a.batch]) for i in range(0, len(seqs), a.batch)])
        torch.cuda.synchronize()
        clock, frames = clock+time.time()-t, frames+len(seqs)*a.steps
    runs['still'] = seqs[:, H-1:H].expand(-1, a.steps, -1, -1, -1, -1)
    for i, s0 in enumerate(starts):
        first = cells(seqs[i, H-1])
        c0 = center(first[0])
        for s in SHOW:
            true = seqs[i, H+s-1]
            want = cells(true)
            c1 = center(want[0])
            moving = ((true-seqs[i, H-1])**2).mean(0) > .02
            row = dict(episode=ep, start=int(s0), step=s, object_moved=None if c0 is None or c1 is None else float(np.linalg.norm(c1-c0)),
                       action_moved=float(np.abs(acts[i, H+s-1, [0, 1, 2, 7, 8, 9]]-acts[i, H-1, [0, 1, 2, 7, 8, 9]]).max()*100))
            for kind, r in runs.items():
                z = r[i, s-1]
                got = first if kind == 'still' else cells(z)
                c = center(got[0])
                e = (z-true)**2
                row.update({f'{kind}/mse': float(e.mean()), f'{kind}/moving_mse': float(e[:, moving].mean()) if moving.any() else None,
                            f'{kind}/object_error': None if c is None or c1 is None else float(np.linalg.norm(c-c1)),
                            f'{kind}/object_iou': float((got[0] & want[0]).sum()/(got[0] | want[0]).sum().clamp(min=1)),
                            f'{kind}/robot_iou': float((got[1] & want[1]).sum()/(got[1] | want[1]).sum().clamp(min=1)),
                            f'{kind}/object_size': float(got[0].sum()/want[0].sum().clamp(min=1))})
            rows.append(row)
    if a.sheet:
        import cv2
        i = int(np.argmax([next(r['object_moved'] or 0 for r in rows if r['episode'] == ep and r['start'] == s and r['step'] == SHOW[-1]) for s in starts]))
        cam = wm.orbit_camera(W=480, H=320)
        line = [np.concatenate([cv2.putText(wm.render(wm.decode(r[i, s-1]), *cam, background=False).copy(), f'{tag} +{s/10:.1f}s', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 1, cv2.LINE_AA)
                                for s in SHOW], 1) for tag, r in (('true', seqs[:, H:]), (a.name, runs['model']), ('actions held', runs['held']))]
        cv2.imwrite(str(out/f'{a.name}_episode_{ep}.png'), np.concatenate(line, 0)[..., ::-1])
    print('episode', ep, 'done', flush=True)
mean = lambda v: float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None
summary = {}
for group, keep in (('all', lambda r: True), ('object moves > 2 cm', lambda r: (r['object_moved'] or 0) > 2)):
    for s in SHOW:
        g = [r for r in rows if r['step'] == s and keep(r)]
        if g:
            summary[f'{group} @ {s/10:.1f}s'] = dict(n=len(g), moved=mean([r['object_moved'] for r in g]), **{k: mean([r[k] for r in g]) for k in g[0] if '/' in k})
data = dict(name=a.name, dynamics=a.dynamics, ms_per_step=1000*clock/frames, gpu=torch.cuda.get_device_name(), summary=summary, rows=rows)
(out/f'{a.name}.json').write_text(json.dumps(data, indent=1))
print(f"{a.name}: {data['ms_per_step']:.1f} ms per predicted frame at batch {a.batch} on {data['gpu']}")
for k, v in summary.items():
    print(f"{k:28s} n {v['n']:3d} moved {v['moved'] or 0:5.2f} cm |", ' | '.join(
        f"{kind}: error {v[kind+'/object_error'] or -1:5.2f} cm, box IoU {v[kind+'/object_iou']:.2f}, arm IoU {v[kind+'/robot_iou']:.2f}, moving MSE {v[kind+'/moving_mse'] or 0:.3f}" for kind in ('model', 'held', 'still')))
