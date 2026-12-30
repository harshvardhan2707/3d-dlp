"""Which tracking method keeps particles on their object? Scores the tracks in runs/particle_opacity4k/stability2.

usage: tracking_report.py RUN...
Table particles are left out: they hardly move and would flatter every method.
"""
import json
import sys
from pathlib import Path

import numpy as np

names = sys.argv[1:]
sys.argv = sys.argv[:1]
from stability_report import alive, link, owner

folder = Path(__file__).resolve().parents[2]/'runs/particle_opacity4k/stability2'


def by_id(a, b):
    """Slot of b with the same identity, whether or not it is still on; -1 when it is gone."""
    at = {int(c): k for k, c in enumerate(b[:, 7])}
    return np.array([at.get(int(c), -1) for c in a[:, 7]])


def report(episodes, mode, how):
    good, total, why = {10: 0, 30: 0}, {10: 0, 30: 0}, dict(gone=0, off=0, small=0, other_object=0, kept=0)
    chain, hops, follow, on = {10: 0, 30: 0}, [], {}, []
    for e in episodes:
        tr, obj = e[mode], e['object']
        T = len(tr)
        on += [alive(a).sum() for a in tr]
        near = [link(tr[t], tr[t+1], 'nearest') for t in range(T-1)] if how == 'nearest' else None
        for t in range(T):
            mine = np.flatnonzero(alive(tr[t]) & (owner(tr[t]) > 0))
            own = owner(tr[t])
            if t+1 < T:
                to = near[t] if near else by_id(tr[t], tr[t+1])
                still = np.linalg.norm(obj[t+1]-obj[t], axis=1) < .15
                for k in mine:
                    j = to[k]
                    b = tr[t+1][j] if j >= 0 else None
                    r = 'gone' if b is None else 'off' if b[6] <= .5 else 'small' if b[8:].sum() < 8 else 'other_object' if b[8:].argmax() != own[k] else 'kept'
                    why[r] += 1
                    if r == 'kept' and still[own[k]]:
                        hops.append(np.linalg.norm(b[:3]-tr[t][k, :3]))
            for h in good:
                if t+h >= T:
                    continue
                if near:
                    to = np.arange(24)
                    for u in range(h):
                        to = np.where(to >= 0, near[t+u][to], -1)
                else:
                    to = by_id(tr[t], tr[t+h])
                end_on, end_own = alive(tr[t+h]), owner(tr[t+h])
                for k in mine:
                    total[h] += 1
                    j = to[k]
                    if j >= 0 and end_on[j] and end_own[j] == own[k]:
                        good[h] += 1
                        d = obj[t+h, own[k]]-obj[t, own[k]]
                        if h == 10 and np.linalg.norm(d) >= 3:
                            follow.setdefault({1: 'box', 2: 'arm'}.get(own[k], 'gripper'), []).append(((tr[t+h][j, :3]-tr[t][k, :3])@d/(d@d), np.linalg.norm(tr[t+h][j, :3]-tr[t][k, :3]-d)))
    n = max(1, sum(why.values()))
    cover = {}
    for e in episodes:
        for t, a in enumerate(e[mode]):
            own = owner(a)[alive(a)]
            for o, label in ((1, 'box'), (2, 'arm'), (3, 'gripper'), (4, 'gripper')):
                if np.isfinite(e['object'][t, o]).all():
                    cover.setdefault(label, []).append((own == o).any())
    return dict(same_1s=good[10]/max(1, total[10]), same_3s=good[30]/max(1, total[30]), one_step={k: v/n for k, v in why.items()},
                jitter=float(np.median(hops)) if hops else None, active=float(np.mean(on)), covered={k: float(np.mean(v)) for k, v in cover.items()},
                follow={k: dict(n=len(v), share=float(np.median([q[0] for q in v])), miss=float(np.median([q[1] for q in v]))) for k, v in follow.items()})


if __name__ == '__main__':
    for name in names:
        data = {}
        for f in sorted(folder.glob(f'{name}_[0-9].npz')):
            with np.load(f) as z:
                for k in z.files:
                    ep, what = k.split('/')
                    data.setdefault(ep, {})[what] = z[k]
        eps, result = list(data.values()), {}
        print(f'\n{name}: {len(eps)} episodes x {len(eps[0]["fresh"])} frames, table particles left out')
        for mode, how in (('fresh', 'nearest'), ('carry', 'nearest'), ('carry', 'id'), ('keep', 'nearest'), ('keep', 'id'), ('follow', 'nearest'), ('follow', 'id')):
            r = result[f'{mode}/{how}'] = report(eps, mode, how)
            print(f"{mode:7s}{how:8s} same object 1s {r['same_1s']:.2f} 3s {r['same_3s']:.2f} jitter {r['jitter'] or -1:.2f} active {r['active']:.1f}",
                  'one step', {k: round(v, 3) for k, v in r['one_step'].items()}, 'covered', {k: round(v, 2) for k, v in r['covered'].items()},
                  'follow', {k: (v['n'], round(v['share'], 2), round(v['miss'], 1)) for k, v in r['follow'].items()}, flush=True)
        (folder/f'{name}.json').write_text(json.dumps(result, indent=1))
