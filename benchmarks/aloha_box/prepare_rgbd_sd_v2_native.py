"""Export the existing RGB voxels into the released real-world loader's format."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from episode_reconstruction import require_slurm
from train import ROOT, write_json


def main():
    require_slurm()
    source = ROOT / 'data/voxel_cache/rgbd_sd_v2_aug96'
    destination = ROOT / 'data/voxel_cache/rgbd_sd_v2_native'
    source_bytes = (source / 'manifest.json').read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    if destination.exists():
        existing = json.loads((destination / 'manifest.json').read_text())
        if existing['source_manifest_sha256'] != source_hash:
            raise ValueError('Native cache came from a different source manifest')
        print(f'Reusing verified source manifest for {destination}', flush=True)
        return

    original = json.loads(source_bytes)
    grid = original['grid']
    records = sorted((record for part in original['splits'].values() for record in part['episodes']),
                     key=lambda record: record['episode'])
    with TemporaryDirectory(prefix='.uw-native-', dir=destination.parent) as temp:
        path = Path(temp) / 'cache'
        folder = path / 'augmented'
        folder.mkdir(parents=True)
        count = 0
        for record in records:
            source_scene = source / record['path']
            offsets = np.load(source_scene / 'offsets.npy')
            indices = np.load(source_scene / 'indices.npy', mmap_mode='r')
            colors = np.load(source_scene / 'rgb.npy', mmap_mode='r')
            for index, (first, last) in enumerate(zip(offsets[:-1], offsets[1:])):
                coords = np.stack(np.unravel_index(indices[first:last], (grid,) * 3), axis=1)
                filename = f'scene_{record["episode"]:02d}_aug_{index:03d}_voxels.pt'
                torch.save(dict(compressed=True, shape=[3, grid, grid, grid],
                                coords=torch.from_numpy(coords.astype(np.int16)),
                                values=torch.from_numpy(colors[first:last].copy())), folder / filename)
                count += 1
        if count != sum(record['frames'] for record in records):
            raise ValueError('Exported cache has an unexpected example count')
        write_json(path / 'manifest.json', dict(source_manifest_sha256=source_hash, count=count, grid=grid,
                                               source_scene_count=len(records), colors='float32, unchanged'))
        path.rename(destination)
        print(f'Exported {count} RGB voxel examples to {destination}', flush=True)


if __name__ == '__main__':
    main()
