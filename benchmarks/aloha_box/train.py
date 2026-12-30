"""Run a timed 3D-DLP-VC training and validation benchmark."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import threading
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
DLP_ROOT = ROOT / '3d-dlp'
sys.path.insert(0, str(DLP_ROOT))
# Use the CUDA/spconv environment first and the DLP environment for plotting-only dependencies.
sys.path.append('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages')

MIB = 1024 ** 2
LOSS_KEYS = ('loss', 'loss_rec', 'kl', 'psnr', 'fg_mse', 'bg_mse')
TIMING_KEYS = ('h2d_ms', 'forward_ms', 'backward_ms', 'optimizer_ms')
STEP_FIELDS = ('phase', 'epoch', 'batch', 'step', 'samples', 'timing_warmup', 'utc', 'data_wait_ms',
               'step_wall_ms', *TIMING_KEYS, 'cuda_elapsed_ms', 'allocated_mib', 'reserved_mib',
               'peak_allocated_mib', 'peak_reserved_mib', *LOSS_KEYS)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(message):
    print(f'[{utc()}] {message}', flush=True)


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


class CachedBox(Dataset):
    def __init__(self, directory, split, manifest):
        self.rgb = np.load(directory / f'{split}_rgb.npy', mmap_mode='r')
        self.occupancy = np.load(directory / f'{split}_occ.npy', mmap_mode='r')
        self.ids = manifest['splits'][split]['frames']
        grid = manifest['grid']
        if self.rgb.shape != (len(self.ids), 3, grid, grid, grid) or len(self.occupancy) != len(self.ids):
            raise ValueError(f'Inconsistent {split} cache')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        rgb = torch.from_numpy(self.rgb[index].astype(np.float32))
        mask = np.unpackbits(self.occupancy[index], count=rgb[0].numel()).reshape(rgb.shape[1:])
        return rgb, torch.from_numpy(mask.astype(bool)), torch.tensor(self.ids[index])


def nvidia_csv(kind, fields, gpu=None):
    cmd = ['nvidia-smi', f'--query-{kind}={",".join(fields)}', '--format=csv,noheader,nounits']
    if gpu is not None:
        cmd.extend(['-i', gpu])
    output = subprocess.check_output(cmd, text=True, timeout=12)
    return [[part.strip() for part in row] for row in csv.reader(io.StringIO(output)) if row]


def gpu_metadata():
    props = torch.cuda.get_device_properties(0)
    fields = ('uuid', 'name', 'pci.bus_id', 'memory.total', 'driver_version')
    uuid = str(getattr(props, 'uuid', '')).lower().removeprefix('gpu-')
    devices = nvidia_csv('gpu', fields)
    selected = next((r for r in devices if r[0].lower().removeprefix('gpu-') == uuid), None)
    if selected is None and len(devices) == 1:
        selected = devices[0]
    if selected is None:
        ids = os.environ.get('SLURM_JOB_GPUS', os.environ.get('CUDA_VISIBLE_DEVICES', '')).split(',')
        selected = nvidia_csv('gpu', fields, ids[0] or '0')[0]
    return dict(zip(fields, selected), torch_device=props.name, compute_capability=[props.major, props.minor],
                pid=os.getpid(), torch_total_mib=round(props.total_memory / MIB, 2))


def monitor_gpu(gpu, path, stop):
    fields = ('memory.used', 'memory.free', 'utilization.gpu', 'utilization.memory',
              'temperature.gpu', 'power.draw', 'clocks.sm', 'clocks.mem', 'pstate')
    with path.open('w', newline='', buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(('utc', 'gpu_uuid', *fields, 'training_pid_memory_mib'))
        while not stop.is_set():
            try:
                values = nvidia_csv('gpu', fields, gpu)[0]
                apps = nvidia_csv('compute-apps', ('gpu_uuid', 'pid', 'used_gpu_memory'))
                memory = next((used for uid, pid, used in apps if uid == gpu and pid == str(os.getpid())), '')
                writer.writerow((utc(), gpu, *values, memory))
            except (OSError, subprocess.SubprocessError, IndexError) as e:
                log(f'NVIDIA telemetry sample failed: {e}')
            stop.wait(2)


def new_model(model_config, backend, output, seed):
    from modules import modules as model_modules
    from modules.vision_modules import Encoder as SparseEncoder
    from modules.vision_modules_dense import Encoder as DenseEncoder
    from voxel_models import DLP

    def construct(encoder):
        old = model_modules.Encoder
        model_modules.Encoder = encoder
        try:
            return DLP(**model_config)
        finally:
            model_modules.Encoder = old

    initial = output.parent / 'initial_weights.pt'
    key = hashlib.sha256(json.dumps([seed, model_config], sort_keys=True).encode()).hexdigest()
    if not initial.exists():
        torch.manual_seed(seed)
        reference = construct(DenseEncoder)
        temp = output / 'initial_weights.tmp'
        torch.save({'model': reference.state_dict(), 'key': key}, temp)
        try:
            os.link(temp, initial)
        except FileExistsError:
            pass
        finally:
            temp.unlink()
        del reference
    payload = torch.load(initial, map_location='cpu', weights_only=True)
    if payload['key'] != key:
        raise ValueError('The comparison initialization uses different model settings')
    model = construct(SparseEncoder if backend == 'sparse' else DenseEncoder)
    model.load_state_dict(payload['model'], strict=True)
    return model, initial


def breakdown(rows):
    durations = [r['step_wall_ms'] for r in rows]
    samples = sum(r['samples'] for r in rows)
    result = dict(steps=len(rows), samples=samples, mean_step_ms=statistics.mean(durations),
                  median_step_ms=statistics.median(durations), p95_step_ms=float(np.percentile(durations, 95)),
                  samples_per_second_including_data_wait=samples * 1000 / sum(r['step_wall_ms'] + r['data_wait_ms'] for r in rows))
    for k in ('data_wait_ms', 'cuda_elapsed_ms', *TIMING_KEYS):
        result[f'mean_{k}'] = statistics.mean(r[k] for r in rows)
    for k in ('peak_allocated_mib', 'peak_reserved_mib'):
        result[k] = max(r[k] for r in rows)
    for k in LOSS_KEYS:
        valid = [r for r in rows if r[k] is not None]
        if valid:
            result[k] = sum(r[k] * r['samples'] for r in valid) / sum(r['samples'] for r in valid)
    return result


def run_phase(model, loader, optimizer, config, epoch, device, writer, step, output,
              batch_offset=0, on_train_batch=None, save_validation_example=True):
    started = time.perf_counter()
    train = optimizer is not None
    phase = 'train' if train else 'val'
    model.train(train)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    rows = []
    data_start = time.perf_counter()
    final_batch = batch_offset + len(loader)
    for batch, (rgb, occ, ids) in enumerate(loader, batch_offset + 1):
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        events[0].record()
        x = rgb.to(device, non_blocking=True)
        mask = occ.to(device, non_blocking=True)
        events[1].record()
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            out = model(x, deterministic=not train, warmup=train and epoch <= config['warmup_epochs'],
                        with_loss=True, gt_occ_mask=mask, **config['loss'])
        losses = out['loss_dict']
        events[2].record()
        if train:
            losses['loss'].backward()
        events[3].record()
        if train:
            optimizer.step()
        events[4].record()
        events[4].synchronize()
        wall_ms = (time.perf_counter() - start) * 1000
        stats = {k: float(losses[k].detach().mean().item()) if k in losses else None for k in LOSS_KEYS}
        if not all(v is None or math.isfinite(v) for v in stats.values()):
            raise FloatingPointError(f'Nonfinite {phase} metrics at epoch {epoch}, batch {batch}: {stats}')
        step += int(train)
        row = dict(phase=phase, epoch=epoch, batch=batch, step=step, samples=len(rgb),
                   timing_warmup=train and step <= config['timing_warmup_steps'], utc=utc(),
                   data_wait_ms=(start - data_start) * 1000, step_wall_ms=wall_ms,
                   cuda_elapsed_ms=events[0].elapsed_time(events[4]),
                   allocated_mib=torch.cuda.memory_allocated(device) / MIB,
                   reserved_mib=torch.cuda.memory_reserved(device) / MIB,
                   peak_allocated_mib=torch.cuda.max_memory_allocated(device) / MIB,
                   peak_reserved_mib=torch.cuda.max_memory_reserved(device) / MIB, **stats)
        for i, name in enumerate(TIMING_KEYS):
            row[name] = events[i].elapsed_time(events[i + 1])
        writer.writerow(row)
        rows.append(row)
        if batch == batch_offset + 1 or batch % 25 == 0 or batch == final_batch:
            log(f'{phase} epoch {epoch} batch {batch}/{final_batch} | {wall_ms:.1f} ms | '
                f'peak {row["peak_allocated_mib"]:.0f} MiB allocated / {row["peak_reserved_mib"]:.0f} MiB reserved | '
                f'loss {stats["loss"]:.5f}, PSNR {stats["psnr"]:.2f} dB')
        if not train and batch == 1 and save_validation_example:
            np.savez_compressed(output / f'validation_examples_epoch{epoch}.npz', ids=ids.numpy(),
                                target=rgb.numpy().astype(np.float16),
                                reconstruction=out['rec'].detach().cpu().numpy().astype(np.float16))
        del x, mask, out, losses
        if train and on_train_batch is not None and on_train_batch(row):
            break
        data_start = time.perf_counter()
    result = breakdown(rows)
    result['phase_wall_seconds'] = time.perf_counter() - started
    return rows, result, step


def main(args):
    if not os.environ.get('SLURM_JOB_ID') or platform.node().split('.')[0] == 'grogu':
        raise RuntimeError('Run only on a GROGU Slurm GPU compute node')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible GPU is required')
    started = time.perf_counter()
    config = json.loads(args.config.read_text())
    cache = ROOT / config['voxel_cache']
    cache_bytes = (cache / 'manifest.json').read_bytes()
    manifest = json.loads(cache_bytes)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / 'config.json', config)
    cache_hash = hashlib.sha256(cache_bytes).hexdigest()
    device = torch.device('cuda', 0)
    log('Initializing CUDA on the Slurm-assigned device')
    torch.empty(1, device=device).fill_(1)
    torch.cuda.synchronize(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = gpu_metadata()
    versions = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), numpy=np.__version__,
                    spconv=importlib.metadata.version('spconv-cu126'))
    write_json(args.output / 'hardware.json', dict(gpu=gpu, backend=args.backend, versions=versions,
               host=platform.node(), slurm={k: os.environ.get(k) for k in ('SLURM_JOB_ID', 'SLURM_JOB_GPUS',
               'SLURM_CPUS_PER_TASK', 'CUDA_VISIBLE_DEVICES', 'SLURM_JOB_PARTITION')}, manifest_sha256=cache_hash,
               precision='FP32', tf32=False))
    log(f'GPU {gpu["name"]} ({gpu["uuid"]}), {gpu["torch_total_mib"]:.0f} MiB total; backend={args.backend}; {versions}')
    stop = threading.Event()
    monitor = threading.Thread(target=monitor_gpu, args=(gpu['uuid'], args.output / 'gpu_samples.csv', stop), daemon=True)
    monitor.start()
    try:
        model, initial = new_model(config['model'], args.backend, args.output, config['seed'])
        model.to(device)
        seed = config['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        datasets = {split: CachedBox(cache, split, manifest) for split in ('train', 'val')}
        log(f'Initialization {initial}; {sum(p.numel() for p in model.parameters()):,} parameters; '
            f'{len(datasets["train"])} train and {len(datasets["val"])} validation frames; '
            f'cache SHA256 {cache_hash}; train occupancy {manifest["splits"]["train"]["mean_occupancy"]:.4%}')
        loaders = {split: DataLoader(ds, batch_size=config['batch_size'], shuffle=split == 'train',
                                     num_workers=config['loader_workers'], pin_memory=True, persistent_workers=True,
                                     generator=torch.Generator().manual_seed(seed)) for split, ds in datasets.items()}
        optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], betas=config['adam_betas'],
                                     eps=config['adam_eps'], weight_decay=config['weight_decay'])
        summary = dict(backend=args.backend, gpu=gpu, cache_manifest_sha256=cache_hash, epochs=[], status='running')
        train_steps = []
        step = 0
        with (args.output / 'steps.csv').open('w', newline='', buffering=1) as stream:
            writer = csv.DictWriter(stream, fieldnames=STEP_FIELDS)
            writer.writeheader()
            for epoch in range(1, config['epochs'] + 1):
                rows, train, step = run_phase(model, loaders['train'], optimizer, config, epoch, device, writer, step, args.output)
                train_steps.extend(rows)
                _, val, _ = run_phase(model, loaders['val'], None, config, epoch, device, writer, step, args.output)
                summary['epochs'].append(dict(epoch=epoch, train=train, val=val))
                log(f'Epoch {epoch}: train {train["phase_wall_seconds"]:.2f} s, val {val["phase_wall_seconds"]:.2f} s, '
                    f'val PSNR {val["psnr"]:.3f} dB, val occupied RGB MSE {val["fg_mse"]:.6f}')
                pending = args.output / 'last.tmp'
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                                backend=args.backend, config=config, cache_manifest_sha256=cache_hash), pending)
                pending.replace(args.output / 'last.pt')
                write_json(args.output / 'summary.json', summary)
        summary['steady_state_train'] = breakdown([r for r in train_steps if not r['timing_warmup']])
        summary['total_wall_seconds'] = time.perf_counter() - started
        summary['status'] = 'complete'
        write_json(args.output / 'summary.json', summary)
        log(f'Complete: {json.dumps(summary["steady_state_train"], sort_keys=True)}')
    finally:
        stop.set()
        monitor.join()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('sparse', 'dense'), required=True)
    main(parser.parse_args())
