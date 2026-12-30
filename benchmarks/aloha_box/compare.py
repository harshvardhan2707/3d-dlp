"""Summarize two finished Box Packing benchmarks using their logged measurements."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

MIB_PER_GIB = 1024
VALIDATION_KEYS = ('psnr', 'fg_mse', 'loss', 'loss_rec', 'kl')


def read_run(path):
    summary = json.loads((path / 'summary.json').read_text())
    hardware = json.loads((path / 'hardware.json').read_text())
    config = json.loads((path / 'config.json').read_text())
    if summary['status'] != 'complete':
        raise ValueError(f'Run has not completed: {path}')
    with (path / 'steps.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != sum(epoch[phase]['steps'] for epoch in summary['epochs'] for phase in ('train', 'val')):
        raise ValueError(f'Step log is incomplete: {path}')
    with (path / 'gpu_samples.csv').open(newline='') as stream:
        gpu_rows = list(csv.DictReader(stream))

    train_rows = [r for r in rows if r['phase'] == 'train']
    first_logged_step = train_rows[0]['utc']

    def gpu_values(key):
        return [float(row[key]) for row in gpu_rows if row['utc'] >= first_logged_step
                and row[key] not in ('', '[N/A]', 'N/A', '[Not Supported]')]

    process_memory = gpu_values('training_pid_memory_mib')
    final_val = summary['epochs'][-1]['val']
    steady = summary['steady_state_train']
    metrics = dict(
        backend=summary['backend'],
        gpu=hardware['gpu']['name'],
        gpu_uuid=hardware['gpu']['uuid'],
        node=hardware['host'],
        driver=hardware['gpu']['driver_version'],
        versions=hardware['versions'],
        job_id=hardware['slurm']['SLURM_JOB_ID'],
        manifest_sha256=summary['cache_manifest_sha256'],
        config=config,
        train_steps=len(train_rows),
        measured_steps=steady['steps'],
        train_seconds=sum(e['train']['phase_wall_seconds'] for e in summary['epochs']),
        val_seconds=sum(e['val']['phase_wall_seconds'] for e in summary['epochs']),
        median_step_ms=steady['median_step_ms'],
        mean_step_ms=steady['mean_step_ms'],
        p95_step_ms=steady['p95_step_ms'],
        mean_forward_ms=steady['mean_forward_ms'],
        mean_backward_ms=steady['mean_backward_ms'],
        samples_per_second=steady['samples_per_second_including_data_wait'],
        peak_allocated_mib=max(float(r['peak_allocated_mib']) for r in train_rows),
        peak_reserved_mib=max(float(r['peak_reserved_mib']) for r in train_rows),
        peak_driver_process_mib=max(process_memory) if process_memory else None,
        median_driver_process_mib=median(process_memory) if process_memory else None,
        gpu_samples=len(gpu_rows),
        final_validation={key: final_val[key] for key in VALIDATION_KEYS if key in final_val},
        epochs=summary['epochs'],
    )
    return metrics, rows


def compare(dense_path, sparse_path, output):
    dense, dense_rows = read_run(dense_path)
    sparse, sparse_rows = read_run(sparse_path)
    for key in ('gpu', 'config', 'manifest_sha256', 'versions', 'train_steps', 'measured_steps'):
        if dense[key] != sparse[key]:
            raise ValueError(f'Dense and sparse runs differ in {key}')
    if dense['backend'] != 'dense' or sparse['backend'] != 'sparse':
        raise ValueError('Specify the dense and sparse runs in that order')
    if [(r['phase'], r['epoch'], r['batch'], r['samples'], r['timing_warmup']) for r in dense_rows] != [
            (r['phase'], r['epoch'], r['batch'], r['samples'], r['timing_warmup']) for r in sparse_rows]:
        raise ValueError('The runs logged different training or validation batch layouts')
    ratios = {
        'dense_over_sparse_median_step': dense['median_step_ms'] / sparse['median_step_ms'],
        'dense_over_sparse_training_seconds': dense['train_seconds'] / sparse['train_seconds'],
        'sparse_minus_dense_validation_psnr_db': sparse['final_validation']['psnr'] - dense['final_validation']['psnr'],
        'sparse_minus_dense_validation_occupied_rgb_mse': sparse['final_validation']['fg_mse'] - dense['final_validation']['fg_mse'],
    }
    output.write_text(json.dumps(dict(dense=dense, sparse=sparse, comparison=ratios), indent=2, allow_nan=False) + '\n')
    for run in (dense, sparse):
        val = run['final_validation']
        driver_peak = run['peak_driver_process_mib']
        driver_str = f'{driver_peak / MIB_PER_GIB:.2f} GiB' if driver_peak is not None else 'unavailable'
        print(f'{run["backend"]} job {run["job_id"]} | {run["gpu"]}, {run["node"]}, driver {run["driver"]} | '
              f'{run["train_steps"]} steps, {run["train_seconds"]:.2f} s train, '
              f'{run["median_step_ms"]:.2f} ms median step | '
              f'{run["peak_allocated_mib"] / MIB_PER_GIB:.2f} GiB peak allocated, '
              f'{run["peak_reserved_mib"] / MIB_PER_GIB:.2f} GiB peak reserved, '
              f'{driver_str} sampled peak driver process memory | '
              f'validation {val["psnr"]:.3f} dB PSNR, {val["fg_mse"]:.6f} occupied RGB MSE')
    print(f'Dense/sparse median step ratio: {ratios["dense_over_sparse_median_step"]:.4f}')
    print(f'Dense/sparse training wall-time ratio: {ratios["dense_over_sparse_training_seconds"]:.4f}')
    print(f'Sparse minus dense final validation: {ratios["sparse_minus_dense_validation_psnr_db"]:+.3f} dB PSNR, '
          f'{ratios["sparse_minus_dense_validation_occupied_rgb_mse"]:+.6f} occupied RGB MSE')
    print(f'Comparison JSON: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dense', type=Path)
    parser.add_argument('sparse', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args.dense, args.sparse, args.output)
