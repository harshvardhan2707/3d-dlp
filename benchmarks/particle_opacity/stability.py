"""Do particles keep their identity over consecutive frames? Encodes held-out Box Packing video, no training.

usage: stability.py RUN SHARD SHARDS      (writes runs/particle_opacity4k/stability/RUN_SHARD.npz)
       stability_report.py                (compares and scores the tracks)

Three ways to encode the same 100 consecutive frames (10 Hz) of each held-out episode:
fresh   as trained: K-means starts from a new random draw in every frame
fixed   the same random seed in every frame
carry   K-means starts from the previous frame's centers, so cluster k can stay the same piece
keep    carry, and the 24 clusters picked in the first frame stay picked
follow  no K-means after the first frame: each particle starts where the model last put it
A second fresh pass encodes identical input with another draw: any difference is noise from the proposals alone.
"""
import sys

import h5py
import json
import numpy as np
import torch

name, shard, shards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv = sys.argv[:1]
import edit
from edit import load, m, root, slot_weights, volume, xyz

FRAMES = 100
out = root/'runs/particle_opacity4k/stability2'
out.mkdir(parents=True, exist_ok=True)
folder = root/'data/voxel_cache/aloha_rgb64_full'
manifest = json.loads((folder/'manifest.json').read_text())
episodes = [e for e in manifest['splits']['val']['episodes'] if e['task'] == 'box'][shard::shards]


def label_grid(f, t):
    grid = {}
    for k in ('gripper', 'robot'):
        d = f['labels'][k+'/1']
        shape = np.array(d.attrs['shape'])
        pts = np.argwhere(np.unpackbits(d[t], count=int(shape.prod())).reshape(shape))
        grid[k] = np.ravel_multi_index(np.floor((pts+.5)/shape*63).astype(int).T, (64,)*3)
    return grid


def split_grippers(points, last):
    """Two grippers share one label. Two-means, started from the previous frame's centers."""
    c = last if last is not None else points[[points[:, 0].argmin(), points[:, 0].argmax()]].astype(float)
    for _ in range(10):
        a = np.linalg.norm(points[:, None]-c[None], axis=2).argmin(1)
        c = np.stack([points[a == k].mean(0) if (a == k).any() else c[k] for k in range(2)])
    return a, c


@torch.inference_mode()
def main():
    net, now, path, cut, loss = load(name)
    f = edit.data[0]
    net(volume(f['v'], f['color']), meta=f['meta'], deterministic=True)  # Materializes the lazy projection.
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model'], strict=True)
    km = net.prior_module.rgb_km
    start, lloyd, memory = km._batched_kmeans_pp_init, km._batched_kmeans, dict(centers=None, carry=False)
    km._batched_kmeans_pp_init = lambda X, K: memory['centers'].clone() if memory['carry'] and memory['centers'] is not None else start(X, K)

    def remember(X, K, **k):
        C, A = lloyd(X, K, **k)
        memory['centers'] = C
        return C, A
    km._batched_kmeans = remember
    keep = {}
    for e in episodes:
        path = folder/e['path']
        off, ids, rgb = [np.load(path/(k+'.npy'), mmap_mode='r') for k in ('offsets', 'indices', 'rgb')]
        first = (e['frames']-FRAMES)//2
        clip, kinds, centers, last = [], [], [], None
        with h5py.File(root/'data/processed/box/val'/f"episode_{e['episode']}.hdf5") as h:
            for t in range(first, first+FRAMES):
                v = ids[off[t]:off[t+1]].astype(np.int64)
                lab, kind = label_grid(h, t), np.full(64**3, -1)
                level = v//4096
                kind[v] = np.where(level > np.bincount(level).argmax()+1, 1, 0)  # 0 table, 1 box
                kind[np.intersect1d(v, lab['robot'])] = 2
                g = np.intersect1d(v, lab['gripper'])
                if len(g) >= 10:
                    a, last = split_grippers(xyz(g), last)
                    kind[g] = 3+a
                clip.append(volume(v, np.asarray(rgb[off[t]:off[t+1]], np.float32)))
                kinds.append(torch.from_numpy(kind).cuda())
                centers.append([xyz(np.flatnonzero(kind == c)).mean(0) if (kind == c).sum() >= 10 else [np.nan]*3 for c in range(5)])
        res = dict(object=np.array(centers))
        for mode in ('fresh', 'again', 'carry', 'keep', 'follow'):
            memory.update(centers=None, carry=mode in ('carry', 'keep'))
            got, ids = [], torch.arange(64, device='cuda')
            for i, x in enumerate(clip):
                torch.manual_seed({'fresh': 1000+i, 'again': 5000+i}.get(mode, 42))
                if mode == 'follow' and i:
                    kp, cov = p['z'].reshape(1, 24, 3).float().clamp(-1, 1)[:, order], cov
                else:
                    kp, cov = net.prior_module.encode_prior(x)
                    if mode in ('keep', 'follow'):
                        if not i:  # The model's own rule: the 24 most compact clusters.
                            ids = cov[0].diagonal(dim1=-2, dim2=-1).sum(-1).topk(24, largest=False).indices
                        kp, cov = kp[:, ids], cov[:, ids]
                p = net(x, meta=dict(kmeans_kp=kp, kmeans_cov=cov), deterministic=True)
                gap, cid = torch.cdist(p['z_base'].reshape(24, 3).float(), kp.reshape(-1, 3).float()).min(1)
                assert gap.max() < 1e-3, float(gap.max())
                order, cid = cid.argsort(), ids[cid]  # Slots are sorted by compactness again in every frame.
                each = slot_weights(p['alpha_masks'].reshape(1, 24, -1), now.get('honest'))[0]*now['each'].reshape(24, -1)
                mass = torch.stack([each[:, kinds[i] == c].sum(1) for c in range(5)], 1)
                got.append(torch.cat([(p['z'].reshape(24, 3)+1)*32-.5, p['z_scale'].reshape(24, 3).sigmoid()*32, p['obj_on'].reshape(24, 1), cid[:, None].float(), mass], 1).float().cpu().numpy())
            res[mode] = np.stack(got)  # [frames, 24, z 3 | half size 3 | presence | cluster | mass on table, box, arm, gripper A, gripper B]
        keep.update({f"{e['episode']}/{k}": q for k, q in res.items()})
        print('episode', e['episode'], 'first frame', first, flush=True)
    np.savez_compressed(out/f'{name}_{shard}.npz', **keep)


main()
