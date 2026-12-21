"""Load the existing 64³ caches without rebuilding or resampling the splits."""
from bisect import bisect_right
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PackedAloha(Dataset):
    def __init__(self, cache, split, manifest):
        self.cache = cache
        self.grid = manifest['grid']
        self.episodes = manifest['splits'][split]['episodes']
        self.task_ids = {task: i for i, task in enumerate(manifest['task_order'])}
        self.ends = np.cumsum([record['frames'] for record in self.episodes]).tolist()
        self.files = OrderedDict()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        episode = bisect_right(self.ends, index)
        frame = index - (self.ends[episode - 1] if episode else 0)
        record = self.episodes[episode]
        frame *= record.get('frame_stride', 1)
        path = self.cache / record['path']
        if episode not in self.files:
            self.files[episode] = tuple(np.load(path / f'{name}.npy', mmap_mode='r')
                                        for name in ('offsets', 'indices', 'rgb'))
            if len(self.files) > 32:
                self.files.popitem(last=False)
        self.files.move_to_end(episode)
        offsets, indices, values = self.files[episode]
        start, end = offsets[frame:frame + 2]
        coords = indices[start:end]
        voxel_count = self.grid ** 3
        rgb = np.zeros((3, voxel_count), dtype=np.float32)
        mask = np.zeros(voxel_count, dtype=bool)
        rgb[:, coords] = values[start:end].T
        mask[coords] = True
        shape = (self.grid,) * 3
        return torch.from_numpy(rgb.reshape(3, *shape)), torch.from_numpy(mask.reshape(shape)), torch.tensor(
            [self.task_ids[record['task']], record['episode'], frame])


class PushButtons(Dataset):
    def __init__(self, cache, split, stride):
        self.rows = []
        for ep in json.loads((cache/f'{split}.json').read_text()):
            assert ep['split'] == split
            with np.load(cache/ep['path']) as data:
                coords, colors, offsets = data['indices'], data['colors'], data['offsets']
                for i, frame in enumerate(data['frames']):
                    if frame % stride == 0:
                        part = slice(*offsets[i:i+2])
                        self.rows.append((coords[part], colors[part], ep['episode'], int(frame)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        coords, colors, episode, frame = self.rows[index]
        x = torch.zeros(3, 64**3)
        x[:, coords.astype(np.int64)] = torch.from_numpy(colors.T).float()
        x = x.view(3, 64, 64, 64)
        return x, x.abs().sum(0)>0, torch.tensor([0, episode, frame])


class RGBD(Dataset):
    def __init__(self, cache, split):
        from datasets.point_cloud_datasets.get_dataset import get_point_cloud_dataset
        self.data = get_point_cloud_dataset('realworld_voxel', str(cache), mode=split,
                                            tasks=['augmented'], require_occupancy=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]
        return row['voxels'], row['fg_mask'], self.data.items[index][1]


def load_split(cfg, split):
    cache = Path(cfg['root'])
    if cfg['dataset'] == 'aloha':
        manifest = json.loads((cache/'manifest.json').read_text())
        return PackedAloha(cache, split, manifest)
    if cfg['dataset'] == 'rlbench':
        return PushButtons(cache, 'test' if split == 'val' else split, cfg['frame_stride'])
    return RGBD(cache, split)
