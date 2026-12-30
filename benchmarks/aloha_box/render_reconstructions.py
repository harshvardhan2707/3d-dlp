"""Compare RGB voxel reconstructions from the two completed Box Packing runs."""

import argparse
import json
import os
from pathlib import Path
import socket

import numpy as np
import torch

from train import ROOT, CachedBox


FRAMES = [(3, 0), (53, 150), (94, 270)]


def load_model(backend, run, config, checkpoint_name='last.pt', expected_epoch=None):
    from modules import modules
    from modules.vision_modules import Encoder as SparseEncoder
    from modules.vision_modules_dense import Encoder as DenseEncoder
    from voxel_models import DLP

    original_encoder = modules.Encoder
    modules.Encoder = DenseEncoder if backend == 'dense' else SparseEncoder
    try:
        model = DLP(**config['model'])
    finally:
        modules.Encoder = original_encoder

    checkpoint = run / checkpoint_name
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    epoch = config['epochs'] if expected_epoch is None else expected_epoch
    if saved['backend'] != backend or saved['epoch'] != epoch or saved['config'] != config:
        raise ValueError(f'Unexpected backend, epoch, or configuration in {checkpoint}')
    state = saved['model']
    projection_key = 'decoder_module.particle_dec.cnn_out_proj.weight'
    if projection_key in state:
        decoder = model.decoder_module.particle_dec
        weight = state[projection_key]
        decoder.cnn_out_proj = torch.nn.Conv3d(weight.shape[1], weight.shape[0], weight.shape[2:])
        decoder._cnn_out_proj_inited = True
    model.load_state_dict(state, strict=True)
    model.cuda().eval()
    return model


def reconstruct(backend, run, config, examples):
    model = load_model(backend, run, config)
    torch.manual_seed(config['seed'])

    reconstructions = []
    with torch.no_grad():
        for rgb, _, _ in examples:
            out = model(rgb.unsqueeze(0).cuda(), deterministic=True, warmup=False, with_loss=False)
            reconstruction = out['rec_rgb'].squeeze(0).cpu().numpy()
            if reconstruction.shape != tuple(rgb.shape) or not np.isfinite(reconstruction).all():
                raise ValueError(f'Invalid RGB reconstruction from {run / "last.pt"}')
            reconstructions.append(reconstruction)
    return reconstructions


def brightest_ray(rgb, axis):
    """Show the RGB of the highest mean-intensity voxel along each ray."""
    rays = np.moveaxis(rgb, axis, 0)
    winner = rays.mean(axis=-1).argmax(axis=0)
    return np.take_along_axis(rays, winner[None, ..., None], axis=0)[0]


def plot_example(path, volumes, occupancy, episode, frame, epoch):
    import matplotlib.pyplot as plt

    # The voxel cache uses Z, Y, X order. Show the top surface from positive Z.
    top_occupied = occupancy[::-1].argmax(axis=0)
    has_surface = occupancy.any(axis=0)
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), facecolor='#f5f6f8')
    for column, (title, volume) in enumerate(volumes.items()):
        rgb = np.moveaxis(volume, 0, -1)
        surface = np.take_along_axis(rgb[::-1], top_occupied[None, ..., None], axis=0)[0]
        surface = np.where(has_surface[..., None], surface, 0)
        views = (brightest_ray(rgb, axis=0), brightest_ray(rgb, axis=1), surface)
        for row, view in enumerate(views):
            ax = axes[row, column]
            ax.imshow(view.clip(0, 1), origin='lower', interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0, column].set_title(title, fontsize=12, fontweight='medium', pad=10)

    for row, label in enumerate(('Top projection', 'Front projection', 'RGB on target surface')):
        axes[row, 0].set_ylabel(label, fontsize=10, labelpad=9)
    fig.suptitle(f'Box Packing · Episode {episode} · Frame {frame} · Epoch {epoch}',
                 fontsize=16, fontweight='bold')
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.025, top=0.9, wspace=0.065, hspace=0.10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(args):
    host = socket.gethostname().split('.')[0]
    if host == 'grogu' or not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1:
        raise RuntimeError('Run the reconstructions on one Slurm-assigned GPU')
    jobs = {'dense': args.dense_job, 'sparse': args.sparse_job}
    runs = {backend: ROOT / 'runs' / 'aloha_box' / f'{backend}_{job}' for backend, job in jobs.items()}
    config = json.loads((runs['dense'] / 'config.json').read_text())
    if config != json.loads((runs['sparse'] / 'config.json').read_text()):
        raise ValueError('The two training configurations differ')
    epoch = config['epochs']
    cache = ROOT / config['voxel_cache']
    manifest = json.loads((cache / 'manifest.json').read_text())
    dataset = CachedBox(cache, 'val', manifest)
    input_frames = manifest['splits']['val']['frames']
    examples = [dataset[input_frames.index(list(frame))] for frame in FRAMES]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f'Slurm {os.environ["SLURM_JOB_ID"]} on {host} with {torch.cuda.get_device_name()}')
    print(f'Epoch-{epoch} checkpoints {jobs}; held-out episode/frame pairs {FRAMES}; deterministic FP32')
    predictions = {backend: reconstruct(backend, run, config, examples) for backend, run in runs.items()}
    output_name = 'reconstructions' if epoch == 2 else f'reconstructions_epoch{epoch}'
    output = args.output or ROOT / 'examples' / 'box_packing' / output_name
    output.mkdir(parents=True, exist_ok=True)

    frames = []
    for index, (rgb, mask, ids) in enumerate(examples):
        episode, frame = ids.tolist()
        target, occupancy = rgb.numpy(), mask.numpy()
        dense = predictions['dense'][index]
        sparse = predictions['sparse'][index]
        figure = f'episode_{episode}_frame_{frame}.png'
        plot_example(output / figure, {'Ground truth': target, 'Dense encoder': dense, 'Sparse encoder': sparse},
                     occupancy, episode, frame, epoch)
        metrics = {'episode': episode, 'frame': frame, 'image': figure,
                   'occupied_fraction': float(occupancy.mean())}
        for backend, prediction in (('dense', dense), ('sparse', sparse)):
            squared_error = (prediction - target) ** 2
            metrics[backend] = {'occupied_rgb_mse': float(squared_error[:, occupancy].mean()),
                                'empty_rgb_mse': float(squared_error[:, ~occupancy].mean()),
                                'global_rgb_mse': float(squared_error.mean())}
        frames.append(metrics)
        print(json.dumps(metrics))
    report = dict(slurm_job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(),
                  epoch=epoch, training_jobs=jobs, examples=frames)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense-job', type=int, default=4227621)
    parser.add_argument('--sparse-job', type=int, default=4226541)
    parser.add_argument('--output', type=Path)
    main(parser.parse_args())
