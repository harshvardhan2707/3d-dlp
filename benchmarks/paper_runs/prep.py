"""Checks and test sets for the longer runs. usage: prep.py layer | shapes | stack

layer   is the lazily created decoder layer trained at all in the released trainer? Compares saved checkpoints.
shapes  labeled GenericShapes scenes: 100 validation and 200 test scenes of the training kind, 200 test scenes whose objects may share colors
stack   joins the rendered shards, splits by demo (40 train, 5 validation, 5 test) and reports the table height
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

assert os.environ.get('SLURM_JOB_ID')
root = Path(__file__).resolve().parents[2]
gs, out = root/'data/gs_ref', root/'data/paper_runs'
out.mkdir(exist_ok=True)
KEY = 'decoder_module.particle_dec.cnn_out_proj.weight'


def heights(name, frames):
    """Occupied voxels per level above the fullest one, averaged over frames."""
    rows = []
    for v in frames:
        n = np.bincount(np.asarray(v)//4096, minlength=64)
        rows.append((n.argmax(), *n[n.argmax():n.argmax()+8], n[:n.argmax()].sum(), n.sum()))
    rows = np.array(rows)
    print(name, 'fullest level', np.unique(rows[:, 0]).tolist(), 'voxels at +0..+7', rows[:, 1:9].mean(0).round(1).tolist(), 'below', rows[:, 9].mean().round(1), 'all', rows[:, 10].mean().round(1), flush=True)


def layer():
    a, b = [torch.load(root/f'runs/gs_ref/dense/epoch{e}.pt', weights_only=True, map_location='cpu')['model'] for e in (19, 20)]
    same = [k for k in a if a[k].is_floating_point() and torch.equal(a[k], b[k])]
    print('our run: tensors that did not change between updates 38,000 and 40,000:', [(k, tuple(a[k].shape)) for k in same])
    print('layer change', float((a[KEY]-b[KEY]).abs().max()), 'another decoder layer', max(float((a[k]-b[k]).abs().max()) for k in a if 'particle_dec' in k and 'cnn_out_proj' not in k))
    safe = [np.ndarray, np.dtype, type(np.dtype('uint32'))]
    for func in (np.core.multiarray._reconstruct, np.core.multiarray.scalar):
        safe.extend([func, (func, 'numpy._core.multiarray.'+func.__name__), (func, 'numpy.core.multiarray.'+func.__name__)])
    with torch.serialization.safe_globals(safe):
        ck = torch.load(gs/'best.pt', weights_only=True, map_location='cpu')
    n = sum(v.is_floating_point() for v in ck['model'].values())
    shapes = [tuple(v['exp_avg'].shape) for v in ck['optimizer']['state'].values()]
    w = ck['model'][KEY]
    print('public checkpoint: optimizer tracks', len(shapes), 'tensors; model has', n, 'float tensors; layer shape', tuple(w.shape), 'tracked:', tuple(w.shape) in shapes)
    bound = 1/np.sqrt(w[0].numel())
    print('public layer weights: largest', float(w.abs().max()), 'default random start is uniform within', bound, 'std', float(w.std()), 'uniform std', bound/np.sqrt(3))


def shapes():
    sys.path[:0] = [str(root/'runs/gs_ref/source/dense'), str(gs)]
    sys.path.append('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages')
    import ds_gen_genericshapes_rgb as gen
    for name, seed, mode, count, shard in (('val', 1234+27, 'distinct', 100, 27), ('test', 1234+28, 'distinct', 200, 28), ('test_shared', 990001, 'palette', 200, None)):
        rng = np.random.default_rng(seed)
        old = torch.load(gs/f'packed/{shard:02}.pt', weights_only=True) if shard is not None else None
        rows = []
        for i in range(count):
            pts, cols, labs, k = gen.build_scene(rng, mode)
            bounds = (gen.BOUNDS_MIN, gen.BOUNDS_MAX)
            vox = gen.VoxelGridXYZ(torch.from_numpy(pts), torch.from_numpy(cols), grid_whd=(64,)*3, bounds=bounds, mode='avg_rgb').to_dense().clamp(0, 1).float()
            lab = np.asarray(gen.voxel_labels(pts, labs, (64,)*3, bounds)).reshape(-1)
            occ = (vox.abs().sum(0) > 0).reshape(-1)
            v = occ.nonzero()[:, 0].numpy()
            rgb = vox.reshape(3, -1)[:, occ].T.half().numpy()
            assert (lab[v] >= 0).all()
            if old is not None:  # The same scenes that the packed training files hold.
                a, b = old['offsets'][i:i+2]
                c = old['coords'][a:b].long()
                assert np.array_equal(v, (c[:, 0]*4096+c[:, 1]*64+c[:, 2]).numpy()) and np.array_equal(rgb, old['values'][a:b].numpy())
            rows.append(dict(v=v, color=rgb, labels=lab[v].astype(np.int8), key=(name, i)))
        torch.save(rows, out/f'shapes_{name}.pt')
        heights(f'shapes {name}', [r['v'] for r in rows])
        print(name, len(rows), 'scenes; above the table by +1:', np.mean([(r['labels'][r['v']//4096 > np.bincount(r['v']//4096).argmax()+1] > 0).mean() for r in rows]).round(4), 'of voxels are objects', flush=True)


def stack():
    folder = root/'data/mimicgen_stack'
    rows = []
    for f in sorted(folder.glob('shard_[0-9].npz')):
        z = np.load(f)
        o = z['offsets']
        ids, colors, labels = z['ids'], z['colors'], z['labels']
        rows += [dict(v=ids[a:b].astype(np.int64), color=colors[a:b], labels=labels[a:b], key=('stack', int(d), int(t))) for a, b, (d, t) in zip(o[:-1], o[1:], z['keys'])]
    rows.sort(key=lambda r: r['key'])
    demos = sorted({r['key'][1] for r in rows})
    assert len(demos) == 50, len(demos)
    for name, part in (('train', demos[:40]), ('val', demos[40:45]), ('test', demos[45:])):
        g = [r for r in rows if r['key'][1] in part]
        torch.save(g, out/f'stack_{name}.pt')
        print(name, len(part), 'demos', len(g), 'frames', flush=True)
    heights('stack', [r['v'] for r in rows[::25]])
    lev = np.zeros((5, 64))
    for r in rows[::25]:
        for k in range(5):
            lev[k] += np.bincount(r['v'][r['labels'] == k]//4096, minlength=64)
    for k, n in enumerate(('table', 'robot', 'gripper', 'cubeA', 'cubeB')):
        print(n, {int(z): round(c/len(rows[::25]), 1) for z, c in enumerate(lev[k]) if c})


{'layer': layer, 'shapes': shapes, 'stack': stack}[sys.argv[1]]()
print('PREP OK')
