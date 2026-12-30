"""Download the released Box models from the public dataset repository, and check them without running pickled code."""
import json
from pathlib import Path

import h5py
import torch
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[2]
hub = root/'runs/world_sim/hub'
snapshot_download('jwang771/3d-world-simulator', repo_type='dataset', local_dir=hub, token=False,
                  allow_patterns=['checkpoints/box/vae.pth', 'checkpoints/box/dynamics.pth', 'checkpoints/box/seed_episode_24.h5', 'checkpoints/box/task.json'])
box = hub/'checkpoints/box'
print((box/'task.json').read_text())
for n in ('vae.pth', 'dynamics.pth'):
    try:
        c = torch.load(box/n, map_location='cpu', weights_only=True)
    except Exception as e:
        print(n, 'needs full pickle loading:', str(e)[:600])
        continue
    print(n, {k: (len(v) if isinstance(v, dict) and len(v) > 20 else v if not torch.is_tensor(v) else tuple(v.shape)) for k, v in c.items()})
    for k, v in c.items():
        if isinstance(v, dict) and len(v) > 20:
            print('  ', k, sum(q.numel() for q in v.values() if torch.is_tensor(q))/1e6, 'M parameters')
with h5py.File(box/'seed_episode_24.h5') as f:
    f.visititems(lambda k, d: print(k, getattr(d, 'shape', ''), getattr(d, 'dtype', '')))
    print(dict(f.attrs))
