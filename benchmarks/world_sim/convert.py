"""Load the released files with an allow-list (weights, arrays, numbers only) and save them again as a plain task folder."""
import shutil
from pathlib import Path

import numpy as np
import torch
from numpy._core.multiarray import _reconstruct, scalar

root = Path(__file__).resolve().parents[2]
src, dst = root/'runs/world_sim/hub/checkpoints/box', root/'runs/world_sim/released'
dst.mkdir(parents=True, exist_ok=True)
kinds = [type(np.dtype(t)) for t in (np.float32, np.float64, np.int64, np.int32, np.bool_)]
with torch.serialization.safe_globals([_reconstruct, scalar, (_reconstruct, 'numpy.core.multiarray._reconstruct'), (scalar, 'numpy.core.multiarray.scalar'), np.ndarray, np.dtype, *kinds]):
    for n in ('vae.pth', 'dynamics.pth'):
        c = torch.load(src/n, map_location='cpu', weights_only=True)
        torch.save(c, dst/n)
        print(n)
        for k, v in c.items():
            if isinstance(v, dict) and len(v) > 25:
                print('  ', k, round(sum(q.numel() for q in v.values() if torch.is_tensor(q))/1e6, 2), 'M parameters')
            else:
                print('  ', k, str(v)[:900])
for n in ('task.json', 'seed_episode_24.h5'):
    if not (dst/n).exists():
        (dst/n).symlink_to(src/n)
print('CONVERTED')
