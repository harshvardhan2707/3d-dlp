"""RLBench scoring frames: 200 from held-out episodes, 120 unseen frames of training episodes, 5 examples.

usage: rl_data.py    (writes the frames with their proposals once, so that every run is scored on the same input)
Only Push Buttons and Close Jar have held-out episodes. The other three tasks appear in the group averages by name only.
"""
import json

import numpy as np
import torch
from scipy import ndimage

from shared import presence, root

BANK = root/'runs/particle_opacity4k/rl_heldout.pt'
SEEN = ('open_drawer', 'reach_and_drag', 'turn_tap')
TASKS = ('push_buttons', 'close_jar', *SEEN)
BOUNDS = np.array([[-.6, -.65, .7], [1.2, .65, 1.85]])


def xyz(v):
    return np.column_stack((v % 64, v//64 % 64, v//4096))


def pieces(v):
    """The robot above the table, and the largest other thing standing on the table (button, jar, drawer, tap)."""
    level = v//4096
    table = np.bincount(level).argmax()
    up = v[level > table]
    grid = np.zeros(64**3, bool)
    grid[up] = True
    part = ndimage.label(ndimage.binary_dilation(grid.reshape(64, 64, 64)), np.ones((3, 3, 3)))[0].reshape(-1)[up]
    c = xyz(up)
    base = part[(c[:, 0] < 15) & (abs(c[:, 1]-32) < 9)]  # The robot is bolted to the same spot in every task.
    robot = set(part[c[:, 2] > table+30].tolist())  # The cameras can miss a link, so its upper part may be separate. Nothing else is this tall.
    if len(base):
        robot.add(int(np.bincount(base).argmax()))
    size = np.bincount(part)
    for k in np.flatnonzero(size):
        if k in robot or c[part == k, 2].min() > table+4:  # Floating fragments are not objects on the table.
            size[k] = 0
    found = dict(robot=up[np.isin(part, list(robot)) & (up//4096 > table+3)])
    if size.max() >= 15:
        found['object'] = up[part == size.argmax()]
    return found


def heldout():
    poses = dict(np.load(root/'runs/gripper_check/poses.npz'))
    for r in torch.load(BANK, weights_only=False):  # Written by this file.
        v = r['v'].astype(np.int64)
        regions = pieces(v)
        if r['task'] == 'push_buttons':
            code = np.load(root/f"runs/gripper_check/pure_{r['ep']}.npy")[r['a']:r['b']]
            assert len(code) == len(v)
            far = np.linalg.norm(BOUNDS[0]+(xyz(v)+.5)*(BOUNDS[1]-BOUNDS[0])/63-poses[str(r['ep'])][r['t'], :3], axis=1)
            fingers = v[np.isin(code, [31, 34]) & (far < .09)]
            regions.update(gripper=np.union1d(v[(code == 35) & (far < .16)], fingers), fingers=fingers)
        yield dict(r, v=v, color=np.asarray(r['color'], np.float32), regions=regions, meta={k: q.cuda() for k, q in r['meta'].items()})


def write():
    run = presence('dense', 'learned', 'rlbench')
    m = run.m
    net = m.build('cuda').eval()
    rows = []
    for task, folder in (('push_buttons', 'rlbench'), ('close_jar', 'rlbench_close_jar')):
        for e in json.loads((root/'data'/folder/'test.json').read_text()):
            assert e['split'] == 'test'
            with np.load(root/'data'/folder/e['path']) as f:
                off, ids, rgb, frames = (f[k] for k in ('offsets', 'indices', 'colors', 'frames'))
            pick = np.linspace(0, len(frames)-1, 6).astype(int)
            for n, j in enumerate(pick[1:5]):
                rows.append(dict(task=task, ep=int(e['episode']), t=int(frames[j]), a=int(off[j]), b=int(off[j+1]), v=ids[off[j]:off[j+1]], color=rgb[off[j]:off[j+1]], example=False))
            if e['episode'] == 5:
                rows.append(dict(rows[-2], example=True))
    x = lambda r: torch.zeros(3, 64**3).index_copy_(1, torch.from_numpy(r['v'].astype(np.int64)), torch.from_numpy(np.asarray(r['color'], np.float32).T.copy())).view(3, 64, 64, 64)
    m.seed()
    with torch.no_grad():
        for i in range(0, len(rows), 8):
            kp, cov = net.prior_module.encode_prior(torch.stack([x(r) for r in rows[i:i+8]]).cuda())
            for j, r in enumerate(rows[i:i+8]):
                r['meta'] = dict(kmeans_kp=kp[j:j+1].cpu(), kmeans_cov=cov[j:j+1].cpu())
    for r in [r for r in rows if r['example']]:  # Same proposals as the scored copy of that frame.
        r['meta'] = next(q['meta'] for q in rows if not q['example'] and (q['task'], q['ep'], q['t']) == (r['task'], r['ep'], r['t']))
    used = set(run.dataset().keys)
    full = run.TrainingFrames()
    prior = torch.load(run.base/'train_prior.pt', weights_only=True, map_location='cpu')
    assert prior['keys'] == full.keys
    for task in SEEN:
        free = [i for i, k in enumerate(full.keys) if k[0] == task and k not in used]
        chosen = [free[j] for j in np.linspace(0, len(free)-1, 40).astype(int)]
        for i in [*chosen, chosen[20]]:
            v, rgb = full.rows[i]
            rows.append(dict(task=task, ep=full.keys[i][1], t=full.keys[i][2], v=v, color=rgb, example=False, meta={k: q[i:i+1].clone() for k, q in prior['meta'].items()}))
        rows[-1]['example'] = True
    rows.sort(key=lambda r: r['example'])  # Scored frames first.
    torch.save(rows, BANK)
    sizes = {}
    for r in heldout():
        for k, q in r['regions'].items():
            sizes.setdefault((r['task'], k), []).append(len(q))
    print({t: sum(r['task'] == t and not r['example'] for r in rows) for t in TASKS})
    for k, s in sorted(sizes.items()):
        print(k, 'frames', len(s), 'voxels min/median/max', min(s), int(np.median(s)), max(s))


if __name__ == '__main__':
    write()
