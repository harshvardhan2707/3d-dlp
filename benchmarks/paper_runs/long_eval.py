"""One scorecard for every long run: reconstruction, decomposition and control on labeled held-out scenes.

usage: long_eval.py shapes|stack RUN[/WEIGHTS.pt] ...     (RUN is a folder in runs/paper_runs/DATA)
       long_eval.py shapes public finished                (public checkpoint, and our finished 40,000-update original run)

The display cutoff of each model is chosen by IoU on validation scenes, then used on the test scenes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from long_run import BUDGET, adapt, build, config, grid, root

data, names = sys.argv[1], sys.argv[2:]
sys.argv = sys.argv[:1]
CUTS = (.05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8)
STEP, NEAR = 10, 2
OBJECTS = {k: 'object' for k in range(1, 9)} if data == 'shapes' else {1: 'robot', 2: 'gripper', 3: 'cube', 4: 'cube'}
FEWEST = 30 if data == 'shapes' else 4
out = root/'runs/paper_runs'/data
out.mkdir(parents=True, exist_ok=True)

xyz = lambda v: np.column_stack((v % 64, v//64 % 64, v//4096))
flat = lambda c: c[:, 0]+64*c[:, 1]+4096*c[:, 2]


def shifted(c, d):
    c = c+d
    return flat(c[((c >= 0) & (c < 64)).all(1)])


def direction(R, full):
    """The upward or horizontal move that stays in the grid and lands on the fewest occupied voxels."""
    c, best = xyz(R), None
    for axis, sign in ((2, 1), (0, 1), (0, -1), (1, 1), (1, -1)):
        d = np.zeros(3, int)
        d[axis] = sign*STEP
        to = shifted(c, d)
        bad = len(R)-len(to)+full[to].sum()
        if best is None or bad < best[0]:
            best = bad, d
    return best[1]


@torch.inference_mode()
def evaluate(net, now, method, rows, cut, seed=42, control=True):
    from decomposition import assign, scores
    from losses import above_table
    ours, result = method == 'ours', []
    for i, r in enumerate(rows):
        x = grid([(r['v'], np.asarray(r['color'], np.float32))])
        torch.manual_seed(seed+i)
        p = net(x, deterministic=True, warmup=False, with_loss=False)
        strength = lambda d: (now['occ'] if ours else d['rec_rgb'].float().norm(dim=1)).reshape(-1)
        rec, sure, truth = p['rec_rgb'].float().reshape(3, -1), strength(p), (x.abs().sum(1) > 0).reshape(-1)
        up = above_table(x, 0 if data == 'stack' else 1).reshape(-1)
        s = dict(active=int((p['obj_on'] > .5).sum()))
        for c in CUTS if cut is None else (cut,):
            hit = sure >= c
            s[f'iou@{c}'] = float((hit & truth).sum()/(hit | truth).sum())
            s[f'iou_up@{c}'] = float((hit & truth & up).sum()/((hit | truth) & up).sum().clamp(min=1))
            s[f'size@{c}'] = float((hit & up).sum()/(truth & up).sum().clamp(min=1))
        if cut is None:
            result.append(s)
            continue
        goal = x.reshape(3, -1)
        psnr = lambda e: float(-10*e.square().mean().clamp(min=1e-10).log10())
        shown = rec*(sure >= cut) if ours else rec  # Our model leaves a voxel empty below its cutoff. The released model has only the color itself.
        there = goal.norm(dim=0) > .1  # The repository's mask.
        s['psnr'] = psnr((shown-goal)[:, there])
        s['psnr_any'] = psnr((rec-goal)[:, there])  # Color wherever the surface is, also where the model would not show it.
        s['psnr_objects'] = psnr((shown-goal)[:, truth & up])
        s['repo_iou'] = float(((shown.norm(dim=0) > .1) & there).sum()/((shown.norm(dim=0) > .1) | there).sum())
        seen = truth.nonzero()[:, 0]
        labels = np.asarray(r['labels']).astype(int)
        assert np.array_equal(seen.cpu().numpy(), np.sort(r['v'])) and np.array_equal(r['v'], np.sort(r['v']))
        for rule, slot in assign(p, now).items():
            k = scores(slot[seen].cpu().numpy(), np.where(labels > 0, labels, -1), labels > 0)
            s.update({f'{rule}_{q}': w for q, w in k.items()})
        if control:
            n = p['z'].reshape(-1, 3).shape[0]
            z, centers, before = p['z'].reshape(n, 3), ((p['z'].reshape(n, 3)+1)*32-.5).cpu().numpy(), (sure >= cut).cpu().numpy()
            full, moves = truth.cpu().numpy(), []
            for k, kind in OBJECTS.items():
                R = r['v'][labels == k]
                if len(R) < FEWEST:
                    continue
                held = R[before[R]]
                m = dict(kind=kind, n=len(R), held=len(held))
                near = cKDTree(xyz(R)).query(centers)[0] <= NEAR
                m['near'] = int(near.sum())
                if len(held):
                    d = direction(R, full)
                    move = torch.as_tensor(d/32, device='cuda', dtype=z.dtype)*torch.as_tensor(near, device='cuda')[:, None]
                    q = net.decode_all((z+move).view_as(p['z']), p['z_scale'], p['z_features'], p['obj_on'], p['z_depth'], p['z_bg_features'], p['z_context'])
                    after = (strength(q) >= cut).cpu().numpy()
                    target = np.zeros(64**3, bool)
                    target[shifted(xyz(held), d)] = True
                    leave, free = held[~target[held]], np.flatnonzero(target & ~before)
                    others = r['v'][(labels != k)]
                    others = others[before[others] & ~target[others]]
                    m.update(leave=len(leave), stay=int(after[leave].sum()), free=len(free), arrive=int(after[free].sum()), others=len(others), lost=int((~after[others]).sum()))
                moves.append(m)
            s['moves'] = moves
        result.append(s)
    return result


def average(rows):
    keys = sorted(set().union(*rows)-{'moves'})
    r = {k: float(np.mean([q[k] for q in rows if k in q])) for k in keys}
    moves = [m for q in rows for m in q.get('moves', [])]
    for kind in sorted({m['kind'] for m in moves}):
        g = [m for m in moves if m['kind'] == kind]
        t = lambda k: sum(m.get(k, 0) for m in g)
        r[f'move_{kind}'] = dict(objects=len(g), found=t('held')/t('n'), left_behind=t('stay')/max(1, t('leave')), arrived=t('arrive')/max(1, t('free')),
                                 others_lost=t('lost')/max(1, t('others')), no_particle=float(np.mean([m['near'] == 0 for m in g])))
    return r


def main():
    sets = {n: torch.load(root/f'data/paper_runs/{data}_{n}.pt', weights_only=False) for n in (('val', 'test', 'test_shared') if data == 'shapes' else ('val', 'test'))}  # Written by prep.py.
    if data == 'stack':
        sets = {k: v[::5] for k, v in sets.items()}
    for name in names:
        if name in ('public', 'finished'):
            path = root/('data/gs_ref/reference.pt' if name == 'public' else 'runs/gs_ref/dense/epoch20.pt')
            method, margin, step, folder, code = 'original', 0, 38000 if name == 'public' else 40000, out/name, 'release'
        else:
            run, _, file = name.partition('/')
            folder = out/run
            s = json.loads((folder/'settings.json').read_text())
            path, method, margin, step = folder/(file or 'final.pt'), s['method'], s['margin'], None
            code = s.get('code', 'release')
        folder.mkdir(exist_ok=True)
        net, _ = build(config(data, code), 0, folder, data, code)
        from train_all import restore_projection
        now = adapt(net, method, margin)
        ck = torch.load(path, weights_only=True, map_location='cpu')
        restore_projection(net, ck['model'], 'cuda')
        net.load_state_dict(ck['model'], strict=True)
        from decomposition import watch
        watch(net, now, method == 'ours')
        net.eval()
        val = average(evaluate(net, now, method, sets['val'], None))
        cut = max(CUTS, key=lambda c: val[f'iou@{c}'])
        report = dict(name=name, method=method, step=ck.get('step', step), cut=cut)
        for k in sets:
            if k != 'val':
                rows = evaluate(net, now, method, sets[k], cut)
                report[k], report[f'{k}_rows'] = average(rows), rows
        (folder/f'scores_{Path(path).stem}.json').write_text(json.dumps(report))
        for k in sets:
            if k != 'val':
                print(name, k, 'cut', cut, {q: w if isinstance(w, dict) and not any(isinstance(e, float) for e in w.values()) else {e: round(f, 3) for e, f in w.items()} if isinstance(w, dict) else round(w, 3) for q, w in report[k].items()}, flush=True)


main()
