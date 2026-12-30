"""Train one 3D-DLP encoder on voxel data with restartable Slurm segments."""

import argparse
from bisect import bisect_right
from collections import OrderedDict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import threading
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from train import ROOT, STEP_FIELDS, gpu_metadata, log, monitor_gpu, new_model, run_phase, write_json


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


class GenericShapes(Dataset):
    def __init__(self, cache, split, splits):
        self.cache = cache / 'scenes' / split
        self.scene_ids = splits[split]

    def __len__(self):
        return len(self.scene_ids)

    def __getitem__(self, index):
        scene = self.scene_ids[index]
        path = self.cache / f'{scene // 1000:03d}' / f'scene_{scene:05d}.pt'
        payload = torch.load(path, map_location='cpu', weights_only=True)
        rgb = torch.zeros(payload['shape'], dtype=torch.float32)
        z, y, x = payload['coords'].long().T
        rgb[:, z, y, x] = payload['values'].float().T
        return rgb, rgb.abs().sum(0) > 0, torch.tensor([0, scene, 0])


def generic_shapes_manifest(cache):
    files = [(cache / name).read_bytes() for name in ('COMPLETE.json', 'settings.json', 'splits.json')]
    completion, settings, splits = map(json.loads, files)
    counts = {'train': 32000, 'val': 4000, 'test': 4000}
    if (settings['version'] != 'generic-shapes-rgb-instance-v1' or completion['split_counts'] != counts
            or {split: len(ids) for split, ids in splits.items()} != counts
            or sorted(scene for ids in splits.values() for scene in ids) != list(range(40000))):
        raise ValueError('Expected the complete 40,000-scene GenericShapes corpus with disjoint splits')
    return splits, hashlib.sha256(b'\0'.join(files)).hexdigest()


def restore_projection(model, state, device):
    key = 'decoder_module.particle_dec.cnn_out_proj.weight'
    if key in state:
        weight = state[key]
        decoder = model.decoder_module.particle_dec
        decoder.cnn_out_proj = torch.nn.Conv3d(weight.shape[1], weight.shape[0], weight.shape[2:]).to(device)
        decoder._cnn_out_proj_inited = True


def main(args):
    start = time.monotonic()
    job = os.environ.get('SLURM_JOB_ID')
    host = socket.gethostname()
    if not job or host.split('.')[0] == 'grogu' or torch.cuda.device_count() != 1:
        raise RuntimeError('Use one GROGU Slurm-assigned GPU')
    config = json.loads(args.config.read_text())
    cache = ROOT / config['voxel_cache']
    if config.get('dataset') == 'generic_shapes':
        splits, cache_hash = generic_shapes_manifest(cache)
        dataset = {split: GenericShapes(cache, split, splits) for split in ('train', 'val')}
        tasks = ['generic_shapes']
    else:
        manifest_bytes = (cache / 'manifest.json').read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest['format'] != 'packed_aloha' or manifest['grid'] != config['model']['image_size']:
            raise ValueError('Expected a packed ALOHA cache at the configured voxel resolution')
        cache_hash = hashlib.sha256(manifest_bytes).hexdigest()
        dataset = {split: PackedAloha(cache, split, manifest) for split in ('train', 'val')}
        tasks = manifest['task_order']
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / 'last.pt'
    steps_file = out / 'steps.csv'
    device = torch.device('cuda', 0)
    torch.ones(1, device=device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = gpu_metadata()
    restart = os.environ.get('SLURM_RESTART_COUNT')
    segment = f'{job}_{restart}' if restart else job
    write_json(out / f'hardware_{segment}.json', dict(host=host, gpu=gpu, backend=args.backend,
               slurm_job=job, torch=torch.__version__, cuda=torch.version.cuda, manifest_sha256=cache_hash))
    write_json(out / 'config.json', config)
    model, initial = new_model(config['model'], args.backend, out, config['seed'])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], betas=config['adam_betas'],
                                 eps=config['adam_eps'], weight_decay=config['weight_decay'])
    state = dict(epoch=0, next_epoch=1, batch=0, step=0, csv_offset=0, epochs=[], train_seconds=0.0)
    torch.manual_seed(config['seed'])
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
        if (saved['config'], saved['cache_manifest_sha256'], saved['backend']) != (config, cache_hash, args.backend):
            raise ValueError('Resume checkpoint does not match this run')
        restore_projection(model, saved['model'], device)
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        state = {key: saved[key] for key in state}
        del saved
        with steps_file.open('r+b') as stream:
            stream.truncate(state['csv_offset'])
    elif steps_file.exists() and steps_file.stat().st_size:
        raise ValueError(f'{steps_file} exists without a checkpoint; use a fresh output directory')

    batch_size = config['batch_size']
    batches = math.ceil(len(dataset['train']) / batch_size)
    total_epochs = config['epochs']
    log(f'{args.backend} {gpu["name"]} {host} Slurm {job}; initial {initial}; '
        f'tasks {tasks}, {len(dataset["train"])} train and {len(dataset["val"])} validation samples; '
        f'{batches} batches/epoch, starting epoch {state["next_epoch"]} batch {state["batch"] + 1}')
    load_args = dict(batch_size=batch_size, num_workers=config['loader_workers'], pin_memory=True,
                     persistent_workers=config['loader_workers'] > 0, generator=torch.Generator().manual_seed(config['seed']))
    val = DataLoader(dataset['val'], **load_args)
    deadline = start + args.segment_seconds
    stop = threading.Event()
    monitor = threading.Thread(target=monitor_gpu, args=(gpu['uuid'], out / f'gpu_samples_{segment}.csv', stop), daemon=True)
    monitor.start()
    try:
        with steps_file.open('a', newline='', buffering=1) as stream:
            writer = csv.DictWriter(stream, fieldnames=STEP_FIELDS)
            if not state['csv_offset']:
                writer.writeheader()

            def save(keep_best=False, milestone=None):
                stream.flush()
                state['csv_offset'] = stream.tell()
                pending = checkpoint.with_suffix('.tmp')
                torch.save(dict(**state, model=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
                                backend=args.backend, cache_manifest_sha256=cache_hash,
                                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), pending)
                if keep_best:
                    best_pending = out / '.best.tmp'
                    best_pending.unlink(missing_ok=True)
                    os.link(pending, best_pending)
                    best_pending.replace(out / 'best.pt')
                if milestone is not None:
                    snapshot = out / f'epoch_{milestone:03d}.pt'
                    snapshot.unlink(missing_ok=True)
                    os.link(pending, snapshot)
                pending.replace(checkpoint)
                summary = {key: state[key] for key in ('epoch', 'next_epoch', 'batch', 'step', 'epochs')}
                summary.update(status='complete' if state['epoch'] == total_epochs else 'running', backend=args.backend,
                               total_epochs=total_epochs, batches_per_epoch=batches, train_frames=len(dataset['train']),
                               val_frames=len(dataset['val']), cache_manifest_sha256=cache_hash, last_job=job)
                if config.get('keep_best') and state['epochs']:
                    best = min(state['epochs'], key=lambda row: row['val']['fg_mse'])
                    summary['best_validation'] = dict(epoch=best['epoch'], occupied_rgb_mse=best['val']['fg_mse'])
                write_json(out / 'summary.json', summary)

            if not checkpoint.exists():
                save()
            for epoch in range(state['next_epoch'], total_epochs + 1):
                offset = state['batch']
                if offset < batches:
                    permutation = torch.randperm(len(dataset['train']), generator=torch.Generator().manual_seed(
                        config['seed'] + epoch)).tolist()
                    loader = DataLoader(dataset['train'], sampler=permutation[offset * batch_size:], **load_args)

                    def batch_checkpoint(row):
                        state['batch'], state['step'] = row['batch'], row['step']
                        state['train_seconds'] += (row['step_wall_ms'] + row['data_wait_ms']) / 1000
                        expired = time.monotonic() >= deadline
                        if expired or row['step'] % 2000 == 0 or (
                                config.get('checkpoint_before_validation', True) and row['batch'] == batches):
                            save()
                        return expired

                    run_phase(model, loader, optimizer, config, epoch, device, writer, state['step'], out,
                              batch_offset=offset, on_train_batch=batch_checkpoint)
                    del loader
                if time.monotonic() >= deadline:
                    log(f'Paused at epoch {epoch} batch {state["batch"]}/{batches}, step {state["step"]}')
                    return
                interval = config.get('validation_example_interval', 1)
                keep_example = epoch == 1 or epoch == total_epochs or epoch % interval == 0
                _, metrics, _ = run_phase(model, val, None, config, epoch, device, writer, state['step'], out,
                                           save_validation_example=keep_example)
                is_best = config.get('keep_best', False) and metrics['fg_mse'] < min(
                    (row['val']['fg_mse'] for row in state['epochs']), default=float('inf'))
                state['epochs'].append(dict(epoch=epoch, train=dict(steps=batches, samples=len(dataset['train']),
                    phase_wall_seconds=state['train_seconds']), val=metrics))
                state.update(epoch=epoch, next_epoch=epoch + 1, batch=0, train_seconds=0.0)
                save(keep_best=is_best, milestone=epoch if epoch in config.get('milestones', ()) else None)
                log(f'Epoch {epoch}/{total_epochs}: validation occupied RGB MSE {metrics["fg_mse"]:.6f}')
                if time.monotonic() >= deadline:
                    return
    finally:
        stop.set()
        monitor.join(timeout=3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('dense', 'sparse'), required=True)
    parser.add_argument('--segment-seconds', type=int, default=20 * 3600)
    main(parser.parse_args())
