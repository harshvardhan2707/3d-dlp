"""Build a resumable, frame-complete cache for the four-task ALOHA release."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import socket
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from prepare import ROOT, TASKS, iter_episode_voxels


CACHE = ROOT / 'data' / 'voxel_cache' / 'aloha_rgb64_full'
SOURCE = ROOT / 'logs' / 'aloha_all_source_manifest.json'
GRID = 64


def write_json(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2) + '\n')
    pending.replace(path)


def download(path, entry, url):
    subprocess.run(['curl', '-fsSL', '--retry', '4', '--connect-timeout', '25', '--speed-time', '90',
                    '--speed-limit', '1024', '-o', str(path), url + '/' + entry['path']], check=True)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(data)
    if path.stat().st_size != entry['size'] or digest.hexdigest() != entry['lfs']['oid']:
        raise ValueError(f'Size or digest mismatch for {entry["path"]}')


def write_episode(job):
    task, entry, split, bounds, url, revision = job
    source = ROOT / entry['path']
    episode_id = int(source.stem.rsplit('_', 1)[1])
    parent = CACHE / task
    target = parent / source.stem
    if target.is_dir():
        ready = json.loads((target / 'manifest.json').read_text())
        if ready['source_hash'] != entry['lfs']['oid'] or ready['revision'] != revision:
            raise ValueError(f'Existing cache has a different source for {target}')
        return ready

    staging = nullcontext()
    if not source.exists():
        destination = Path('/scratch')
        if not destination.is_dir() or shutil.disk_usage(destination).free < 8 * entry['size']:
            destination = CACHE / '.staging'
            destination.mkdir(exist_ok=True)
        try:
            staging = TemporaryDirectory(prefix=f'aloha-{task}-{episode_id}-', dir=destination)
        except OSError as error:
            if error.errno != 28 or destination != Path('/scratch'):
                raise
            destination = CACHE / '.staging'
            destination.mkdir(exist_ok=True)
            staging = TemporaryDirectory(prefix=f'aloha-{task}-{episode_id}-', dir=destination)
    with staging as scratch:
        if scratch is not None:
            source = Path(scratch) / source.name
            download(source, entry, url)
        elif source.stat().st_size != entry['size']:
            raise ValueError(f'Existing raw file has an unexpected size: {source}')

        indices, colors, offsets = [], [], [0]
        for rgb, packed, count in iter_episode_voxels(source, episode_id, None, GRID, bounds):
            active = np.flatnonzero(np.unpackbits(packed))
            indices.append(active.astype(np.uint32))
            colors.append(rgb.reshape(3, -1)[:, active].T.copy())
            offsets.append(offsets[-1] + count)
        frames = len(offsets) - 1
        if not frames:
            raise ValueError(f'No frames in {source}')

    with TemporaryDirectory(prefix=f'.{source.stem}-', dir=parent) as temporary:
        shard = Path(temporary) / 'shard'
        shard.mkdir()
        np.save(shard / 'indices.npy', np.concatenate(indices))
        np.save(shard / 'rgb.npy', np.concatenate(colors))
        np.save(shard / 'offsets.npy', np.array(offsets, dtype=np.int64))
        report = dict(task=task, episode=episode_id, split=split, frames=frames, occupied=offsets[-1],
                      path=str(target.relative_to(CACHE)), source_hash=entry['lfs']['oid'], revision=revision)
        write_json(shard / 'manifest.json', report)
        shard.replace(target)
    print(f'{task}/{episode_id} {split}: {frames} frames', flush=True)
    return report


def prepare_task(task, workers, manifest):
    source = manifest['tasks'][task]
    split_by_episode = {episode: split for split, ids in source['splits'].items() for episode in ids}
    bounds = [[TASKS[task][f'{axis}_range'][side] for axis in 'xyz'] for side in range(2)]
    url = f'https://huggingface.co/datasets/{manifest["repository"]}/resolve/{manifest["revision"]}'
    path = CACHE / task
    path.mkdir(parents=True, exist_ok=True)
    jobs = [(task, entry, split_by_episode[int(Path(entry['path']).stem.rsplit('_', 1)[1])],
             bounds, url, manifest['revision']) for entry in source['files']]
    with ProcessPoolExecutor(max_workers=workers) as workers_pool:
        reports = list(workers_pool.map(write_episode, jobs))
    reports.sort(key=lambda report: report['episode'])
    write_json(path / 'manifest.json', dict(bounds_xyz=bounds, episodes=reports))
    print(f'{task} complete: {sum(r["frames"] for r in reports)} frames, {len(reports)} episodes')


def combine(manifest):
    tasks = {task: json.loads((CACHE / task / 'manifest.json').read_text()) for task in manifest['tasks']}
    splits = {}
    for split in ('train', 'val'):
        selected = [episode for task in tasks.values() for episode in task['episodes'] if episode['split'] == split]
        for task, metadata in manifest['tasks'].items():
            assert sorted(r['episode'] for r in selected if r['task'] == task) == sorted(metadata['splits'][split])
        frame_count = sum(r['frames'] for r in selected)
        splits[split] = dict(episodes=selected, frame_count=frame_count,
                             mean_occupancy=sum(r['occupied'] for r in selected) / (frame_count * GRID ** 3))
        print(f'{split}: {len(selected)} episodes, {frame_count} frames')
    write_json(CACHE / 'manifest.json', dict(format='packed_aloha', grid=GRID, stride=1, splits=splits,
                                            task_order=list(tasks), source_revision=manifest['revision'],
                                            bounds_xyz={task: value['bounds_xyz'] for task, value in tasks.items()}))


if __name__ == '__main__':
    if not os.environ.get('SLURM_JOB_ID') or socket.gethostname().split('.')[0] == 'grogu':
        raise RuntimeError('Run on a GROGU Slurm compute node')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=(*TASKS, 'combine'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads(SOURCE.read_text())
    if args.task == 'combine':
        combine(manifest)
    else:
        prepare_task(args.task, args.workers, manifest)
