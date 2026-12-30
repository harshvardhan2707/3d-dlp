"""Cache the released RGB-D-SD-v2 tabletop augmentation in packed RGB voxels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from episode_reconstruction import require_slurm
from train import write_json
from scripts import real_world_augment_dataset as augment
from scripts.preprocess_realworld_voxels import VoxelGridXYZ, center_scale_unit_cube, safe_tensor


def prepare_scene(source, output, scene, count, seed):
    np.random.seed(seed + scene)
    points = augment.load_ply(source / f'{scene:02d}.ply')
    labels = augment.load_labels(source / f'{scene:02d}.label')
    if len(points) != len(labels):
        raise ValueError(f'Point and label counts differ for scene {scene:02d}')
    if augment.find_table_label(points, labels) is None:
        print(f'Scene {scene:02d} has no qualifying table segment', flush=True)
        return None
    del points, labels

    indices, colors, offsets = [], [], [0]
    digest = hashlib.sha256()

    def pack_cloud(cloud, _):
        pts = np.concatenate((cloud.xyz, cloud.rgb.astype(np.float32) / 255.0), axis=1)
        pts = center_scale_unit_cube(pts)
        voxel = VoxelGridXYZ(safe_tensor(pts[:, :3]), safe_tensor(pts[:, 3:]), mode='avg_rgb')
        rgb = voxel.to_dense().numpy().reshape(3, -1)
        active = np.flatnonzero(np.any(rgb != 0, axis=0)).astype(np.uint32)
        if not len(active) or not np.isfinite(rgb).all():
            raise ValueError(f'Invalid RGB voxel grid for scene {scene:02d}')
        values = rgb[:, active].T.copy()
        indices.append(active)
        colors.append(values)
        offsets.append(offsets[-1] + len(active))
        digest.update(active.tobytes())
        digest.update(values.tobytes())

    # Keep the released rearrangement code and replace its PLY output with the released voxelization.
    original_save = augment.save_ply
    augment.save_ply = pack_cloud
    try:
        success = augment.process_scene(scene, source, output, count, verbose=False)
    finally:
        augment.save_ply = original_save
    if not success or len(indices) != count:
        raise RuntimeError(f'Upstream augmentation did not finish source scene {scene:02d}')

    path = f'scene_{scene:02d}'
    folder = output / path
    folder.mkdir()
    np.save(folder / 'indices.npy', np.concatenate(indices))
    np.save(folder / 'rgb.npy', np.concatenate(colors))
    np.save(folder / 'offsets.npy', np.asarray(offsets, dtype=np.int64))
    print(f'Scene {scene:02d} produced {count} RGB voxel examples', flush=True)
    return dict(task='rgbd_sd_v2', episode=scene, frames=count, path=path,
                occupied_voxels=offsets[-1], sha256=digest.hexdigest())


def main(args):
    require_slurm()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if (args.output / 'manifest.json').exists():
        print(f'Reusing completed cache at {args.output}', flush=True)
        return
    with TemporaryDirectory(prefix='.rgbd-sd-v2-', dir=args.output.parent) as temp:
        output = Path(temp) / 'cache'
        output.mkdir()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(prepare_scene, args.source, output, scene, args.count, args.seed)
                       for scene in range(1, 15)]
            records = [future.result() for future in futures]

        usable = [record for record in records if record is not None]
        if len(usable) < 5:
            raise ValueError('Too few usable tables to build independent train, validation and test splits')
        rng = np.random.default_rng(args.seed)
        rng.shuffle(usable)
        held_out = max(1, round(.1 * len(usable)))
        subsets = dict(train=usable[2 * held_out:], val=usable[:held_out], test=usable[held_out:2 * held_out])
        splits = {name: dict(episodes=group, examples=sum(row['frames'] for row in group))
                  for name, group in subsets.items()}
        manifest = dict(format='packed_aloha', grid=64, dataset='rgbd_sd_v2', task_order=['rgbd_sd_v2'],
                        source=str(args.source), seed=args.seed, augmentations_per_scene=args.count,
                        splits=splits, omitted_scenes=[i for i, record in enumerate(records, 1) if record is None])
        for name, split in splits.items():
            print(f'{name}: {split["examples"]} examples from scenes '
                  f'{[row["episode"] for row in split["episodes"]]}', flush=True)
        write_json(output / 'manifest.json', manifest)
        output.rename(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=96)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=4)
    main(parser.parse_args())
