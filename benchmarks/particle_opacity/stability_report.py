"""Scores the tracks saved by stability.py. usage: stability_report.py RUN..."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

root = Path(__file__).resolve().parents[2]
folder = root/'runs/particle_opacity4k/stability'
OBJECTS = ('table', 'box', 'arm', 'gripper', 'gripper')
REACH, MASS = 5, 8  # A match may be this many voxels away. A particle counts when it is on and draws this many voxels.


def alive(a):
    return (a[:, 6] > .5) & (a[:, 8:].sum(1) >= MASS)


def link(a, b, how):
    """For each slot of a: the slot of b with the same identity, or -1."""
    on, on2 = alive(a), alive(b)
    to = np.full(24, -1)
    if how == 'slot':
        to[on & on2] = np.flatnonzero(on & on2)
    elif how == 'cluster':
        at = {int(c): k for k, c in enumerate(b[:, 7]) if on2[k]}
        for k in np.flatnonzero(on):
            to[k] = at.get(int(a[k, 7]), -1)
    elif on.any() and on2.any():
        i, j = np.flatnonzero(on), np.flatnonzero(on2)
        d = np.linalg.norm(a[i, None, :3]-b[None, j, :3], axis=2)
        r, c = linear_sum_assignment(np.minimum(d, REACH*4))
        good = d[r, c] <= REACH
        to[i[r[good]]] = j[c[good]]
    return to


def owner(a):
    return a[:, 8:].argmax(1)


def score(episodes, mode, how):
    keep = same = total = 0
    still, chain_total, chain_ok, follow = [], 0, 0, {}
    for ep in episodes:
        tr, obj = ep[mode], ep['object']
        links = [link(tr[t], tr[t+1], how) for t in range(len(tr)-1)]
        for t, to in enumerate(links):
            on = alive(tr[t])
            j = to[on]
            total += on.sum()
            keep += (j >= 0).sum()
            o, o2 = owner(tr[t])[on][j >= 0], owner(tr[t+1])[j[j >= 0]]
            same += (o == o2).sum()
            step = np.linalg.norm(obj[t+1]-obj[t], axis=1)
            hop = np.linalg.norm(tr[t+1][j[j >= 0], :3]-tr[t][on][j >= 0, :3], axis=1)
            still += [h for h, a, b in zip(hop, o, o2) if a == b and a > 0 and step[a] < .15]
        for t in range(0, len(tr)-10):  # Follow each particle for one second.
            shift = obj[t+10]-obj[t]
            for k in np.flatnonzero(alive(tr[t])):
                o, s = owner(tr[t])[k], k
                for u in range(10):
                    s = links[t+u][s]
                    if s < 0:
                        break
                chain_total += 1
                if s >= 0 and owner(tr[t+10])[s] == o:
                    chain_ok += 1
                    d, go = shift[o], tr[t+10][s, :3]-tr[t][k, :3]
                    if o > 0 and np.linalg.norm(d) >= 3:
                        follow.setdefault(OBJECTS[o], []).append((np.linalg.norm(go-d), np.linalg.norm(d), go@d/(d@d)))
    pct = lambda a, b: float(a/max(1, b))
    return dict(kept=pct(keep, total), same_object=pct(same, keep), survives_1s=pct(chain_ok, chain_total), jitter_median=float(np.median(still)) if still else None,
                jitter_p90=float(np.percentile(still, 90)) if still else None, follow={k: dict(n=len(v), error=float(np.mean([q[0] for q in v])), moved=float(np.mean([q[1] for q in v])),
                share=float(np.median([q[2] for q in v]))) for k, v in follow.items()}, still_n=len(still), particles=pct(total, sum(len(e[mode])-1 for e in episodes)))


if __name__ != '__main__':
    sys.argv = sys.argv[:1]
for name in sys.argv[1:]:
    data = {}
    for f in sorted(folder.glob(f'{name}_[0-9].npz')):
        with np.load(f) as z:
            for k in z.files:
                ep, what = k.split('/')
                data.setdefault(ep, {})[what] = z[k]
    eps = list(data.values())
    result = {}
    print(f'\n{name}: {len(eps)} episodes x {len(eps[0]["fresh"])} frames')
    for mode in ('fresh', 'fixed', 'carry'):
        for how in ('slot', 'nearest')+(('cluster',) if mode == 'carry' else ()):
            s = result[f'{mode}/{how}'] = score(eps, mode, how)
            print(f'{mode:6s} by {how:8s}', ' '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}' for k, v in s.items() if k != 'follow'), {k: tuple(round(q, 2) for q in v.values()) for k, v in s['follow'].items()})
    # Identical input, another random draw.
    hops, kept, on = [], 0, 0
    counts = []
    for e in eps:
        for a, b in zip(e['fresh'], e['again']):
            to = link(a, b, 'nearest')
            k = np.flatnonzero(to >= 0)
            hops += np.linalg.norm(a[k, :3]-b[to[k], :3], axis=1).tolist()
            kept, on = kept+len(k), on+alive(a).sum()
            counts.append(alive(a).sum()-alive(b).sum())
    result['same_frame'] = dict(kept=float(kept/on), jitter_median=float(np.median(hops)), jitter_p90=float(np.percentile(hops, 90)), count_change=float(np.abs(counts).mean()))
    print('same frame, another draw:', result['same_frame'])
    # Which objects have a particle at all, frame by frame?
    for mode in ('fresh', 'carry'):
        cover = {}
        for e in eps:
            for t, a in enumerate(e[mode]):
                own = owner(a)[alive(a)]
                for o, label in ((1, 'box'), (2, 'arm'), (3, 'gripper'), (4, 'gripper')):
                    if np.isfinite(e['object'][t, o]).all():
                        cover.setdefault(label, []).append(bool((own == o).any()))
        result[f'{mode}/has_particle'] = {k: float(np.mean(q)) for k, q in cover.items()}
        print(mode, 'object has its own particle:', result[f'{mode}/has_particle'])
    (folder/f'{name}.json').write_text(json.dumps(result, indent=1))
