"""Evaluate two completed RGB voxel runs on the same held-out scenes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch
from torch.utils.data import DataLoader

from episode_reconstruction import SurfaceView, require_slurm
from render_reconstructions import load_model
from train import ROOT, gpu_metadata, log, write_json
from train_all import GenericShapes, PackedAloha, generic_shapes_manifest
from eval.eval_vox import compute_masked_color_psnr, compute_occupancy_iou, evaluate_validation_voxel


@torch.no_grad()
def evaluate(backend, run, config, loader, example_ids, input_hash):
    folder = run / backend
    summary = json.loads((folder / 'summary.json').read_text())
    if (summary['status'], summary['epoch'], summary['cache_manifest_sha256']) != (
            'complete', config['epochs'], input_hash):
        raise ValueError(f'Incomplete training or mismatched data for {backend}')
    model = load_model(backend, folder, config)
    native_metrics = None
    if config.get('dataset') == 'rgbd_sd_v2':
        torch.manual_seed(config['seed'])
        log(f'{backend}: running the released 3D-DLP voxel evaluator')
        native_metrics = evaluate_validation_voxel(
            model, ({'voxels': rgb} for rgb, _, _ in loader), torch.device('cuda', 0), config,
            config['epochs'], save_visuals=False, **config['loss'])
        model.eval()
    torch.manual_seed(config['seed'])
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    fields = ('scene', 'augmentation', 'masked_psnr_db', 'occupancy_iou', 'active_at_05', 'active_at_09', 'sum_on')
    times, rows, examples = [], [], {}
    with (folder / 'test_scenes.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for batch, (rgb, mask, ids) in enumerate(loader):
            target = rgb.cuda(non_blocking=True)
            start.record()
            out = model(target, deterministic=True, with_loss=False)
            end.record()
            end.synchronize()
            if batch >= 5:
                times.append(start.elapsed_time(end))
            reconstruction = out['rec_rgb']
            on = out['obj_on'].reshape(len(rgb), config['model']['n_kp_enc'])
            if not (torch.isfinite(reconstruction).all() and torch.isfinite(on).all()):
                raise FloatingPointError(f'{backend} has nonfinite output in test batch {batch}')
            counts = torch.stack(((on >= .5).sum(1), (on >= .9).sum(1), on.sum(1)), dim=1).cpu().tolist()
            for index, identity in enumerate(map(tuple, ids[:, 1:].tolist())):
                gt, pred = target[index], reconstruction[index]
                row = (*identity, compute_masked_color_psnr(gt, pred), compute_occupancy_iou(gt, pred), *counts[index])
                writer.writerow(row)
                rows.append(row)
                if identity in example_ids:
                    examples[identity] = (rgb[index].numpy().copy(), mask[index].numpy().copy(), pred.cpu().numpy())
            del out, reconstruction, pred
            if batch % 25 == 0:
                log(f'{backend} test batch {batch + 1}/{len(loader)}')
    del model
    torch.cuda.empty_cache()
    with (folder / 'steps.csv').open(newline='') as stream:
        steps = [row for row in csv.DictReader(stream) if row['phase'] == 'train']
    if len(steps) != config['epochs'] * summary['batches_per_epoch']:
        raise ValueError(f'Unexpected number of optimizer steps for {backend}')
    steady = [row for row in steps if row['timing_warmup'] == 'False']
    metrics = {field: statistics.mean(row[i] for row in rows if np.isfinite(row[i]))
               for i, field in enumerate(fields) if i >= 2}
    metrics.update(test_scenes=len(rows), optimizer_steps=len(steps),
                   train_hours=sum(epoch['train']['phase_wall_seconds'] for epoch in summary['epochs']) / 3600,
                   median_step_ms=statistics.median(float(row['step_wall_ms']) for row in steady),
                   peak_allocated_gib=max(float(row['peak_allocated_mib']) for row in steps) / 1024,
                   peak_reserved_gib=max(float(row['peak_reserved_mib']) for row in steps) / 1024,
                   median_inference_batch_ms=statistics.median(times),
                   inference_batch_size=config['batch_size'])
    if native_metrics is not None:
        metrics['native_masked_psnr_db'] = native_metrics['masked_color_psnr']
        metrics['native_occupancy_iou'] = native_metrics['occ_iou']
        write_json(folder / 'native_test_metrics.json', native_metrics)
    return metrics, examples, summary['epochs']


def main(args):
    require_slurm()
    import matplotlib.pyplot as plt

    config = json.loads(args.config.read_text())
    cache = ROOT / config['voxel_cache']
    is_uw = config.get('dataset') == 'rgbd_sd_v2'
    if is_uw:
        manifest_bytes = (cache / 'manifest.json').read_bytes()
        manifest = json.loads(manifest_bytes)
        input_hash = hashlib.sha256(manifest_bytes).hexdigest()
        dataset = PackedAloha(cache, 'test', manifest)
        sample_indices = np.linspace(0, len(dataset) - 1, 6, dtype=int)
        bounds = [[-1] * 3, [1] * 3]
    else:
        splits, input_hash = generic_shapes_manifest(cache)
        dataset = GenericShapes(cache, 'test', splits)
        sample_indices = range(6)
        settings = json.loads((cache / 'settings.json').read_text())
        bounds = [settings['bounds_min'], settings['bounds_max']]
    loader = DataLoader(dataset, batch_size=config['batch_size'], num_workers=config['loader_workers'],
                        pin_memory=True)
    samples = [tuple(dataset[index][2][1:].tolist()) for index in sample_indices]
    metrics, examples, curves = {}, {}, {}
    for backend in ('dense', 'sparse'):
        metrics[backend], examples[backend], curves[backend] = evaluate(
            backend, args.run, config, loader, samples, input_hash)

    view = SurfaceView(config['model']['image_size'], bounds)
    figure, axes = plt.subplots(len(samples), 3, figsize=(8, 2.5 * len(samples)))
    for row, scene in zip(axes, samples):
        gt, mask, dense = examples['dense'][scene]
        sparse = examples['sparse'][scene][2]
        for axis, rgb, occupied in zip(row, (gt, dense, sparse), (mask, None, None)):
            axis.imshow(view.image(rgb, occupied)[0])
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        scene_id, augmentation = scene
        row[0].set_ylabel(f'Scene {scene_id}, aug. {augmentation}' if is_uw else f'Scene {scene_id}')
    for axis, title in zip(axes[0], ('Input', 'Dense encoder', 'Sparse encoder')):
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(args.run / 'reconstructions.png', dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    for backend, epochs in curves.items():
        axis.plot([row['epoch'] for row in epochs], [row['val']['fg_mse'] for row in epochs],
                  label=backend.capitalize(), marker='o', markersize=3)
    axis.set(xlabel='Epoch', ylabel='Validation occupied RGB MSE')
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.run / 'validation_curves.png', dpi=150)
    plt.close(figure)

    write_json(args.run / 'test_metrics.json', dict(**metrics, gpu=gpu_metadata(), cache_sha256=input_hash,
               epoch=config['epochs'], occupancy_threshold=.1))
    labels = {
        'masked_psnr_db': 'Test masked PSNR (dB)', 'occupancy_iou': 'Test occupancy IoU',
        'active_at_05': 'Mean active foreground slots (weight ≥ 0.5)',
        'active_at_09': 'Mean active foreground slots (weight ≥ 0.9)',
        'sum_on': 'Mean sum of foreground weights', 'train_hours': 'Training batches and data loading (hours)',
        'median_step_ms': 'Median training step (ms, excludes loading)',
        'peak_allocated_gib': 'Peak allocated training memory (GiB)',
        'peak_reserved_gib': 'Peak reserved training memory (GiB)',
        'median_inference_batch_ms': f'Median GPU forward time (ms, batch of {config["batch_size"]})',
    }
    if is_uw:
        labels = {
            'native_masked_psnr_db': 'Repo evaluator masked PSNR (dB)',
            'native_occupancy_iou': 'Repo evaluator occupancy IoU',
            **labels,
            'masked_psnr_db': 'Deterministic test masked PSNR (dB)',
            'occupancy_iou': 'Deterministic test occupancy IoU',
        }
    name = 'RGB-D-SD-v2' if is_uw else 'GenericShapes'
    test_set = f'{len(dataset):,} held-out scenes'
    if is_uw:
        sources = ', '.join(str(record['episode']) for record in manifest['splits']['test']['episodes'])
        test_set = f'{len(dataset):,} held-out augmentations from source scene IDs {sources}'
    lines = [f'# {name} dense and sparse comparison', '',
             f'Final epoch {config["epochs"]} checkpoints, {test_set} per encoder.', '',
             '| Metric | Dense | Sparse |', '| --- | ---: | ---: |']
    lines.extend(f'| {label} | {metrics["dense"][key]:.3f} | {metrics["sparse"][key]:.3f} |'
                 for key, label in labels.items())
    speedup = metrics['dense']['train_hours'] / metrics['sparse']['train_hours']
    lines.extend(['', f'Dense-to-sparse training time ratio **{speedup:.2f}×**.'])
    if is_uw:
        lines.extend(['', 'Paper Table 1 reports 21.57 ± 0.78 dB and 0.731 ± 0.04 IoU. '
                      'This run uses a local source-scene split, 96 augmentations per usable scene, and batch size 8. '
                      'The repo evaluator samples latent particles. The deterministic scores use posterior means.'])
    else:
        lines.extend(['', 'Paper Table 1 reports 10.68 ± 0.86 dB and 0.276 ± 0.001 IoU on the original corpus. '
                      'This comparison uses the locally regenerated GenericShapes RGB corpus.'])
    lines.extend(['',
                  '![Matched test reconstructions](reconstructions.png)', '',
                  '![Validation loss curves](validation_curves.png)', ''])
    pending = args.run / 'report.tmp'
    pending.write_text('\n'.join(lines))
    pending.replace(args.run / 'report.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    main(parser.parse_args())
