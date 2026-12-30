"""Build one calibrated RGB voxel cache for both benchmark runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import os
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '3d-world-simulator'))
import h5video
from datasets.aloha_packed import _lift_camera, _unpack_mask
from tasks import TASKS


def voxelize_frame(episode, cameras, frame, grid, lo, hi):
    size = grid ** 3
    counts = np.zeros(size, dtype=np.int64)
    colors = np.zeros((3, size), dtype=np.float64)
    for camera, depth_ds, rgb_ds, mask_ds, intrinsics, extrinsics in cameras:
        depth = depth_ds[frame].astype(np.float32)
        valid = _unpack_mask(mask_ds[frame], *depth.shape)
        valid &= np.isfinite(depth) & (depth > 0)
        bgr = cv2.imdecode(rgb_ds[frame], cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != depth.shape:
            raise ValueError(f'Could not align RGB and depth for {camera}, frame {frame}')
        xyz, rgb, _ = _lift_camera(depth, valid, bgr[..., ::-1], None,
                                   intrinsics[frame], extrinsics[frame])
        keep = np.all((xyz >= lo) & (xyz <= hi), axis=1)
        p = ((xyz[keep] - lo) / (hi - lo) * (grid - 1)).astype(np.int32)
        index = p[:, 0] + grid * (p[:, 1] + grid * p[:, 2])
        counts += np.bincount(index, minlength=size)
        for channel, values in enumerate(rgb[keep].T):
            colors[channel] += np.bincount(index, weights=values, minlength=size)
    occupied = counts > 0
    if not occupied.any():
        raise ValueError(f'Empty Box Packing scene at episode {episode}, frame {frame}')
    colors /= 255 * np.maximum(counts, 1)
    return colors.reshape(3, grid, grid, grid).astype(np.float16), np.packbits(occupied), int(occupied.sum())


def iter_episode_voxels(path, episode_id, frames, grid, bounds):
    h5video.THREADS = 1
    cv2.setNumThreads(1)
    lo, hi = np.asarray(bounds, dtype=np.float32)
    with h5video.File(path, 'r') as episode:
        cameras = []
        for c in episode.attrs['cam_ids']:
            camera = f'camera_{c}'
            images = episode[f'img/{camera}']
            calibration = episode[f'cam/{camera}']
            mask = images['filter_mask'] if 'filter_mask' in images else images['valid_mask']
            cameras.append((camera, images['depth'], images['rgb_in_ir'], mask,
                            calibration['K_ir'], calibration['E_cam2world']))
        if frames is None:
            frames = range(int(episode.attrs['num_frames']))
        for frame in frames:
            yield voxelize_frame(f'{path.parent.name}/{episode_id}', cameras, frame, grid, lo, hi)


def process_episode(args):
    data_dir, episode_id, frames, grid, bounds = args
    path = data_dir / 'packed' / f'episode_{episode_id}.hdf5'
    voxels = np.empty((len(frames), 3, grid, grid, grid), dtype=np.float16)
    masks = np.empty((len(frames), (grid ** 3 + 7) // 8), dtype=np.uint8)
    occupied = []
    for i, (rgb, mask, count) in enumerate(iter_episode_voxels(path, episode_id, frames, grid, bounds)):
        voxels[i], masks[i] = rgb, mask
        occupied.append(count)
    return episode_id, voxels, masks, occupied


def prepare(args):
    started = time.monotonic()
    args.cache.mkdir(parents=True, exist_ok=True)
    split_ids = json.loads((args.data / 'splits.json').read_text())
    revision = json.loads((ROOT / 'logs/box_packing_download.manifest.json').read_text())['revision']
    ranges = TASKS['box']
    bounds = [[ranges[f'{axis}_range'][side] for axis in 'xyz'] for side in range(2)]
    manifest = dict(grid=args.grid, stride=args.stride, bounds_xyz=bounds,
                    source_revision=revision, rgb_dtype='float16', rgb_range=[0, 1], splits={})
    complete = args.cache / 'manifest.json'
    if complete.exists():
        previous = json.loads(complete.read_text())
        for key in ('grid', 'stride', 'bounds_xyz', 'source_revision'):
            if previous[key] != manifest[key]:
                raise ValueError(f'Existing cache differs in {key}: {args.cache}')
        for split in ('train', 'val'):
            count = len(previous['splits'][split]['frames'])
            vox = np.load(args.cache / f'{split}_rgb.npy', mmap_mode='r')
            mask = np.load(args.cache / f'{split}_occ.npy', mmap_mode='r')
            if vox.shape != (count, 3, args.grid, args.grid, args.grid) or mask.shape != (count, (args.grid ** 3 + 7) // 8):
                raise ValueError(f'Existing cache has an invalid {split} shape')
        print(f'Reusing verified voxel cache {args.cache}')
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ('train', 'val'):
            jobs = []
            metadata = []
            for episode_id in sorted(split_ids[split]):
                with h5video.File(args.data / 'packed' / f'episode_{episode_id}.hdf5', 'r') as episode:
                    frames = list(range(0, int(episode.attrs['num_frames']), args.stride))
                jobs.append((args.data, episode_id, frames, args.grid, bounds))
                metadata.extend([[episode_id, frame] for frame in frames])
            count = len(metadata)
            rgb_path = args.cache / f'{split}_rgb.npy'
            occ_path = args.cache / f'{split}_occ.npy'
            rgb = np.lib.format.open_memmap(rgb_path.with_suffix('.part'), mode='w+', dtype=np.float16,
                                           shape=(count, 3, args.grid, args.grid, args.grid))
            occ = np.lib.format.open_memmap(occ_path.with_suffix('.part'), mode='w+', dtype=np.uint8,
                                           shape=(count, (args.grid ** 3 + 7) // 8))
            i = 0
            active = []
            for j, (episode_id, values, masks, occupied) in enumerate(pool.map(process_episode, jobs), 1):
                end = i + len(values)
                rgb[i:end], occ[i:end] = values, masks
                i = end
                active.extend(occupied)
                if j % 8 == 0 or j == len(jobs):
                    print(f'{split}: {j}/{len(jobs)} episodes, {i}/{count} frames, last episode {episode_id}')
            rgb.flush()
            occ.flush()
            del rgb, occ
            os.replace(rgb_path.with_suffix('.part'), rgb_path)
            os.replace(occ_path.with_suffix('.part'), occ_path)
            manifest['splits'][split] = dict(episodes=split_ids[split], frames=metadata,
                                             mean_occupancy=float(np.mean(active) / args.grid ** 3))
            print(f'{split}: mean active fraction {manifest["splits"][split]["mean_occupancy"]:.6f}')
    pending = complete.with_suffix('.part')
    pending.write_text(json.dumps(manifest, indent=2) + '\n')
    os.replace(pending, complete)
    print(f'Complete voxel cache: {args.cache} ({time.monotonic() - started:.1f} s)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--grid', type=int, default=64)
    p.add_argument('--stride', type=int, default=30)
    p.add_argument('--workers', type=int, default=8)
    prepare(p.parse_args())
