"""Do we reproduce the authors' latents of episode 24?   compare_latents.py OUR_FILE"""
import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'3d-world-simulator'))
from datasets.latent_seq import n_frames, read_dense_z
with h5py.File(sys.argv[1]) as a, h5py.File(root/'runs/world_sim/released/seed_episode_24.h5') as b:
    n = min(n_frames(a), n_frames(b))
    print('frames', n_frames(a), n_frames(b), 'actions gap', float(np.abs(a['action'][:n]-b['action'][:n]).max()))
    for t in (0, 60, 150, n-1):
        x, y = read_dense_z(a, [t])[0], read_dense_z(b, [t])[0]
        moved = read_dense_z(b, [max(0, t-10)])[0]
        on = np.unpackbits(b['z_mask'][t]).astype(bool).reshape(x.shape[1:])
        oa, ob = a['obj_occ'][t] > 0, b['obj_occ'][t] > 0
        print(f'frame {t}: MSE all {((x-y)**2).mean():.5f}, filled cells {((x-y)**2)[:, on].mean():.5f} (theirs 1 s earlier: {((moved-y)**2)[:, on].mean():.5f}), '
              f'cosine {float((x*y)[:, on].sum(0).mean()/2):.4f}, object cells {oa.sum()} vs {ob.sum()}, overlap {(oa & ob).sum()/max(1, (oa | ob).sum()):.3f}')
