"""Why are buttons missing, and which part of the robot does the background keep? Held-out frames, saved models, no training.

usage: rl_buttons.py RUN
"""
import json
import os
import sys

import numpy as np
import torch

name = sys.argv[1]
sys.argv = sys.argv[:1]
os.environ.update(EDIT_DATA='rlbench', EDIT_CUT='0.25', EDIT_ON='0')
import edit
from edit import load, root, volume, xyz


@torch.inference_mode()
def main():
    net, now, path, cut, loss = load(name)
    f = edit.data[0]
    net(volume(f['v'], f['color']), meta=f['meta'], deterministic=True)
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model'], strict=True)
    rows, robot = {}, {}
    level = np.zeros((64, 3))  # Robot voxels per height: observed, drawn, drawn by the background alone.
    for f in edit.data:
        if f['example']:
            continue
        p = net(volume(f['v'], f['color']), meta=f['meta'], deterministic=True)
        sure, clear, bg = now['occ'].reshape(-1), p['bg_mask'].reshape(-1), now['bg_occ'].reshape(-1)
        rec, z, half = p['rec_rgb'].reshape(3, -1), (p['z'].reshape(24, 3)+1)*32-.5, p['z_scale'].reshape(24, 3).sigmoid()*32
        gate = p['obj_on'].reshape(24)
        kp = (f['meta']['kmeans_kp'].reshape(64, 3)+1)*31.5
        if 'object' in f['objects']:
            R = f['objects']['object']
            c = torch.as_tensor(xyz(R), device='cuda').float()
            d = torch.cdist(z.float(), c).min(1).values
            near = d <= 2
            near_kp = torch.cdist(kp.float(), c).min(1).values <= 2
            Rt = torch.as_tensor(R, device='cuda')
            e = np.asarray(f['color'])[np.isin(f['v'], R)]
            rows.setdefault(f['task'], []).append((len(R), int(near_kp.sum()), int(near.sum()), int((near & (gate > .5)).sum()), float(gate[near].max()) if near.any() else 0.,
                float(sure[Rt].mean()), float((sure[Rt] >= .25).float().mean()), float(np.linalg.norm(e, axis=1).mean()), float(rec[:, Rt].norm(dim=0).mean()), float((c[:, 2].max()-2).cpu())))
        if 'robot' in f['objects']:
            v = f['objects']['robot']
            Rt = torch.as_tensor(v, device='cuda')
            h = v//4096
            np.add.at(level[:, 0], h, 1)
            np.add.at(level[:, 1], h, (sure[Rt] >= .25).cpu().numpy())
            np.add.at(level[:, 2], h, (bg[Rt] >= .25).cpu().numpy())
    print(name)
    for t, r in rows.items():
        r = np.array(r)
        print(f'{t:15s} n {len(r)}', ' '.join(f'{k} {v:.2f}' for k, v in zip(('voxels', 'proposals_near', 'slots_near', 'slots_on', 'best_gate', 'mean_occ', 'found', 'true_color', 'drawn_color', 'height'), r.mean(0))))
    for lo in range(4, 60, 6):
        a = level[lo:lo+6].sum(0)
        if a[0]:
            print(f'robot height {lo-2}-{lo+3} voxels above table: observed {a[0]/200:.0f}/frame drawn {a[1]/a[0]:.2f} background {a[2]/a[0]:.2f}')


main()
