"""Reconstruct a complete held-out Box Packing episode with both trained encoders."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS = {'dense': 4234499, 'sparse': 4234498}
SOURCE = ROOT / 'data' / 'processed' / 'box'
VAL_CACHE = ROOT / 'data' / 'voxel_cache' / 'box_rgb64_stride30'


def require_slurm():
    if not os.environ.get('SLURM_JOB_ID') or socket.gethostname().split('.')[0] == 'grogu':
        raise RuntimeError('Run on a GROGU Slurm compute node')


def cache_dir(episode):
    return VAL_CACHE.with_name(f'box_rgb64_episode_{episode}')


def prepare_episode(episode, workers):
    from prepare import h5video, process_episode

    require_slurm()
    started = time.perf_counter()
    cache = json.loads((VAL_CACHE / 'manifest.json').read_text())
    validation_frames = cache['splits']['val']['frames']
    references = [(i, frame) for i, (ep, frame) in enumerate(validation_frames) if ep == episode]
    if not references:
        raise ValueError(f'Episode {episode} is outside the held-out split')
    with h5video.File(SOURCE / 'packed' / f'episode_{episode}.hdf5', 'r') as recording:
        camera = int(recording.attrs['cam_ids'][0])
        frame_count = int(recording[f'img/camera_{camera}/rgb_in_ir'].shape[0])
    grid = cache['grid']
    bounds = cache['bounds_xyz']
    output = cache_dir(episode)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'manifest.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous['episode'] != episode or previous['frame_count'] != frame_count or previous['bounds_xyz'] != bounds:
            raise ValueError(f'Cached episode does not match {manifest}')
        print(f'Reusing {frame_count} frames from {output}')
        return
    rgb = np.lib.format.open_memmap(output / 'rgb.npy', mode='w+', dtype='float16',
                                    shape=(frame_count, 3, grid, grid, grid))
    mask = np.lib.format.open_memmap(output / 'occ.npy', mode='w+', dtype='uint8',
                                     shape=(frame_count, (grid ** 3 + 7) // 8))
    chunks = [frames.tolist() for frames in np.array_split(np.arange(frame_count), workers) if len(frames)]
    tasks = [(SOURCE, episode, frames, grid, bounds) for frames in chunks]
    print(f'Voxelizing all {frame_count} frames of held-out episode {episode}')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for frames, (_, voxels, masks, _) in zip(chunks, pool.map(process_episode, tasks)):
            start, end = frames[0], frames[-1] + 1
            rgb[start:end] = voxels
            mask[start:end] = masks
            print(f'Frames {start}–{end - 1} ready')
    rgb.flush()
    mask.flush()
    reference_rgb = np.load(VAL_CACHE / 'val_rgb.npy', mmap_mode='r')
    reference_mask = np.load(VAL_CACHE / 'val_occ.npy', mmap_mode='r')
    for index, frame in references:
        if not (np.array_equal(rgb[frame], reference_rgb[index]) and np.array_equal(mask[frame], reference_mask[index])):
            raise ValueError(f'Frame {frame} differs from the validation cache')
    report = dict(episode=episode, frame_count=frame_count, grid=grid, bounds_xyz=bounds, stride=1,
                  validation_reference_frames=len(references), source_revision=cache['source_revision'],
                  preparation_seconds=time.perf_counter() - started, slurm_job=os.environ['SLURM_JOB_ID'])
    manifest.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


class ObliqueView:
    """A fixed display projection that selects the brightest voxel in each pixel."""

    def __init__(self, grid):
        self.grid = grid
        self.width = round((grid - 1) * 1.35) + 1
        self.height = round((grid - 1) * 1.27) + 1
        self.voxels = grid ** 3
        x, y = self.project(np.indices((grid,) * 3).reshape(3, -1))
        self.pixels = y * self.width + x
        self.indices = np.arange(self.voxels)

    def project(self, zyx):
        z, y, x = zyx
        return np.rint([x + .35 * y, self.height - 1 - (z + .27 * y)]).astype(np.int32)

    def image(self, rgb, occupancy=None):
        flat = rgb.reshape(3, -1).T
        intensity = np.rint(flat.mean(axis=1).clip(0, 1) * 65535).astype(np.int64)
        rank = intensity * self.voxels + self.indices
        best = np.full(self.height * self.width, -1, dtype=np.int64)
        np.maximum.at(best, self.pixels, rank)
        winning = best.reshape(self.height, self.width)
        valid = winning >= 0
        indices = winning % self.voxels
        image = np.where(valid[..., None], flat[indices], 0)
        return image.clip(0, 1), indices, valid


class SurfaceView:
    """An orthographic, depth-tested projection of opaque voxel splats."""

    rgb_threshold = .10

    def __init__(self, grid, bounds_xyz):
        self.grid = grid
        self.width = self.height = 228
        spans = np.diff(np.asarray(bounds_xyz), axis=0)[0, ::-1]
        self.world_scale = spans / spans.max()
        camera = np.array([-.50, -.82, .52])
        camera /= np.linalg.norm(camera)
        right = np.cross([0, 0, 1], camera)
        right /= np.linalg.norm(right)
        up = np.cross(camera, right)
        self.axes = np.stack([right[::-1], -up[::-1]])

        coords = np.indices((grid,) * 3).reshape(3, -1)
        xyz_scaled = coords * self.world_scale[:, None]
        screen = self.axes @ xyz_scaled
        self.origin = (screen.max(axis=1) + screen.min(axis=1)) / 2
        self.scale = (self.width - 15) / np.ptp(screen, axis=1).max()
        self.centers = self.project(coords)
        depth = camera[::-1] @ xyz_scaled
        order = np.argsort(depth, kind='stable')
        self.depth_rank = np.empty(len(order), dtype=np.int64)
        self.depth_rank[order] = np.arange(len(order))
        self.order = order
        radius = max(1, int(np.ceil(self.scale / 2)))
        self.offsets = [(x, y) for x in range(-radius, radius + 1) for y in range(-radius, radius + 1)]

    def project(self, zyx):
        scaled = zyx * (self.world_scale if zyx.ndim == 1 else self.world_scale[:, None])
        screen = self.axes @ scaled
        origin = self.origin if zyx.ndim == 1 else self.origin[:, None]
        return np.rint((screen - origin) * self.scale + (self.width - 1) / 2).astype(np.int32)

    def image(self, rgb, occupancy=None):
        flat = rgb.reshape(3, -1).T
        if occupancy is None:
            occupancy = np.einsum('ij,ij->i', flat, flat) >= self.rgb_threshold ** 2
        active = np.flatnonzero(occupancy)
        x, y = self.centers[:, active]
        depth = self.depth_rank[active]
        winning = np.full(self.width * self.height, -1, dtype=np.int64)
        for dx, dy in self.offsets:
            np.maximum.at(winning, (y + dy) * self.width + x + dx, depth)
        winning = winning.reshape(self.height, self.width)
        visible = winning >= 0
        indices = self.order[winning]
        image = np.where(visible[..., None], flat[indices].clip(0, 1), 1)
        return image, indices, visible


def model_outputs(out, target, mask):
    reconstruction = out['rec_rgb'][0]
    foreground = out['dec_objects'][0]
    background = out['bg_mask'][0] * out['bg_rgb'][0]
    error = (reconstruction - target[0]).square()
    occupied_mse = error[:, mask].mean().item()
    composite_error = (foreground + background - reconstruction).abs().max().item()
    if not (np.isfinite(occupied_mse) and np.isfinite(composite_error)) or composite_error > 1e-6:
        raise ValueError(f'Invalid RGB decomposition, maximum composition error {composite_error}')

    alpha = out['alpha_masks'][0, :, 0]
    winner = alpha.argmax(dim=0)
    strength = alpha.mean(dim=(1, 2, 3))
    return dict(
        rgb=[value.detach().cpu().numpy() for value in (reconstruction, foreground, background)],
        particle=winner.cpu().numpy(), alpha=(1 - out['bg_mask'][0, 0]).cpu().numpy(),
        # The decoder's affine grid uses XYZ, while the raster indexes the volume in ZYX.
        keypoints=out['z'].reshape(-1, 3).flip(-1).cpu().numpy(),
        scales=out['z_scale'].reshape(-1, 3).sigmoid().flip(-1).cpu().numpy(),
        selected=strength.argsort(descending=True)[:6].cpu().numpy(), occupied_mse=occupied_mse,
        composite_error=composite_error,
    )


def render_frame(view, target, results, episode, frame, frame_count, occupancy=None,
                 task_name='Box Packing', epoch_label='Epoch 50', heading=None,
                 frame_label='Frame', particle_caption=None):
    import cv2

    surface = isinstance(view, SurfaceView)
    canvas = np.full((706, 1320, 3), (249, 248, 246) if surface else (24, 20, 17), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    light, muted = ((53, 42, 34), (113, 98, 86)) if surface else ((246, 243, 236), (176, 169, 157))
    columns = ('Target RGB voxels', 'Reconstructed RGB', 'Foreground RGB', 'Background RGB', 'Latent particles')
    positions = np.array([27, 286, 545, 804, 1063])
    palette_hsv = np.array([[[(17 + i * 73) % 180, 175, 240] for i in range(24)]], dtype=np.uint8)
    palette = cv2.cvtColor(palette_hsv, cv2.COLOR_HSV2RGB)[0] / 255.0
    if heading is None:
        heading = f'ALOHA {task_name}  /  Episode {episode}'
    cv2.putText(canvas, heading, (27, 37), font, .82, light, 2, cv2.LINE_AA)
    cv2.putText(canvas, f'{frame_label} {frame + 1:03d} / {frame_count}    {epoch_label}',
                (1003, 36), font, .55, muted, 1, cv2.LINE_AA)
    for left, label in zip(positions, columns):
        cv2.putText(canvas, label, (int(left), 78), font, .55, light, 1, cv2.LINE_AA)
    gt, _, _ = view.image(target, occupancy)
    for row, (backend, data) in enumerate(results.items()):
        y = 116 + row * 278
        label = data.get('label', backend.capitalize() + ' encoder')
        cv2.putText(canvas, label, (27, y - 10), font, .52, muted, 1, cv2.LINE_AA)
        rec, ids, valid = view.image(data['rgb'][0])
        fg, _, _ = view.image(data['rgb'][1])
        bg, _, _ = view.image(data['rgb'][2])
        luminance = rec.mean(axis=-1)
        winners = data['particle'].reshape(-1)[ids]
        alpha = data['alpha'].reshape(-1)[ids]
        labels = palette[winners] * np.minimum(1, .30 + 1.4 * luminance[..., None])
        neutral = np.repeat(luminance[..., None], 3, axis=-1)
        neutral = np.where(valid[..., None], .55 + .45 * neutral, 1) if surface else neutral * .45
        particles = np.where((valid & (alpha >= .12) & (luminance >= .045))[..., None], labels, neutral)
        for left, image in zip(positions, (gt, rec, fg, bg, particles)):
            pixels = (image[..., ::-1] * 255).round().astype(np.uint8)
            canvas[y:y + 228, left:left + 228] = cv2.resize(pixels, (228, 228), interpolation=cv2.INTER_NEAREST)
        panel = canvas[y:y + 228, positions[-1]:positions[-1] + 228]
        scale = np.array([228 / view.width, 228 / view.height])
        for rank, index in reversed(list(enumerate(data['selected']))):
            center = (data['keypoints'][index] + 1) * view.grid / 2 - .5
            color = tuple(int(c) for c in palette[index, ::-1] * (190 if surface else 255))
            if rank < 3:
                half = data['scales'][index] * view.grid / 2
                offsets = np.indices((2, 2, 2)).reshape(3, -1) * 2 - 1
                corners = center[:, None] + half[:, None] * offsets
                points = np.rint(view.project(corners).T * scale).astype(np.int32)
                cv2.polylines(panel, [cv2.convexHull(points)], True, color, 1, cv2.LINE_AA)
            point = tuple(np.rint(view.project(center) * scale).astype(int))
            cv2.circle(panel, point, 5, (16, 16, 16), 3, cv2.LINE_AA)
            cv2.circle(panel, point, 4, color, 2, cv2.LINE_AA)
        if not surface:
            cv2.rectangle(canvas, (27, y - 1), (positions[-1] + 228, y + 228), (48, 42, 35), 1)
    caption = ('Opaque voxel surfaces' if surface else 'Oblique voxel projections')
    cv2.putText(canvas, caption + '  |  Colored regions are dominant particle assignments',
                (27, 660), font, .54, light, 1, cv2.LINE_AA)
    if particle_caption is None:
        particle_caption = 'Circles mark six strongest particle centers. Outlines show the three strongest patch extents.'
    cv2.putText(canvas, particle_caption,
                (27, 687), font, .52, muted, 1, cv2.LINE_AA)
    return canvas


def benchmark_episode(episode, fps, ffmpeg, output, surface=False):
    import cv2
    import torch
    from render_reconstructions import load_model

    require_slurm()
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one Slurm-assigned GPU is required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    cache = cache_dir(episode)
    manifest = json.loads((cache / 'manifest.json').read_text())
    rgb = np.load(cache / 'rgb.npy', mmap_mode='r')
    occupancy = np.load(cache / 'occ.npy', mmap_mode='r')
    frame_count = manifest['frame_count']
    grid = manifest['grid']
    runs = {backend: ROOT / 'runs' / 'aloha_box' / f'{backend}_{job}' for backend, job in RUNS.items()}
    config = json.loads((runs['dense'] / 'config.json').read_text())
    if config != json.loads((runs['sparse'] / 'config.json').read_text()) or config['epochs'] != 50:
        raise ValueError('Expected the matched epoch-50 checkpoints')
    models = {backend: load_model(backend, path, config) for backend, path in runs.items()}
    seed = config['seed']
    gpu = torch.cuda.get_device_name()
    print(f'Slurm {os.environ["SLURM_JOB_ID"]} on {socket.gethostname()} with {gpu}; training jobs {RUNS}')
    print(f'Episode {episode}, {frame_count} source frames, single-frame FP32, paired K-means seed {seed}')

    output = output or ROOT / 'examples' / 'box_packing' / f'episode_{episode}_epoch50'
    output.mkdir(parents=True, exist_ok=True)
    view = SurfaceView(grid, manifest['bounds_xyz']) if surface else ObliqueView(grid)
    preview_frames = {0, frame_count // 2, frame_count - 1}
    temporary_video = output / f'reconstruction_{os.environ["SLURM_JOB_ID"]}.tmp.mp4'
    command = [str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
               '-pixel_format', 'bgr24', '-video_size', '1320x706', '-framerate', str(fps), '-i', '-',
               '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '19',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary_video)]
    rows = []
    warmups = min(10, frame_count)
    with torch.no_grad():
        for i in range(warmups):
            target = torch.from_numpy(rgb[i].astype(np.float32)).unsqueeze(0).cuda()
            for model in models.values():
                torch.manual_seed(seed)
                model(target, deterministic=True, warmup=False, with_loss=False)
        torch.cuda.synchronize()
        with subprocess.Popen(command, stdin=subprocess.PIPE) as video:
            for frame in range(frame_count):
                colors = rgb[frame].astype(np.float32)
                target = torch.from_numpy(colors).unsqueeze(0).cuda()
                occupied = np.unpackbits(occupancy[frame], count=grid ** 3).reshape((grid,) * 3).astype(bool)
                mask = torch.from_numpy(occupied).cuda()
                values = dict(frame=frame)
                outputs = {}
                order = tuple(models) if frame % 2 == 0 else tuple(reversed(models))
                for backend in order:
                    # The K-means proposals sample even when latents use their deterministic mode.
                    torch.manual_seed(seed)
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    out = models[backend](target, deterministic=True, warmup=False, with_loss=False)
                    torch.cuda.synchronize()
                    values[f'{backend}_ms'] = (time.perf_counter() - begin) * 1000
                    outputs[backend] = model_outputs(out, target, mask)
                    values[f'{backend}_occupied_rgb_mse'] = outputs[backend]['occupied_mse']
                    values[f'{backend}_composite_max_abs_error'] = outputs[backend]['composite_error']
                    del out
                rows.append(values)
                image = render_frame(view, colors, {b: outputs[b] for b in models}, episode, frame, frame_count,
                                     occupancy=occupied)
                video.stdin.write(image.tobytes())
                if frame in preview_frames and not cv2.imwrite(str(output / f'frame_{frame:03d}.png'), image):
                    raise OSError(f'Could not write preview for frame {frame}')
                if (frame + 1) % 30 == 0 or frame + 1 == frame_count:
                    print(f'Frame {frame + 1}/{frame_count}; dense {values["dense_ms"]:.1f} ms, sparse {values["sparse_ms"]:.1f} ms')
            video.stdin.close()
            if video.wait() != 0:
                raise RuntimeError('FFmpeg did not finish encoding the episode')
    temporary_video.replace(output / 'reconstruction.mp4')
    with (output / 'per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = dict(episode=episode, frames=frame_count, playback_fps=fps, batch_size=1, precision='FP32',
                  gpu=gpu, host=socket.gethostname(), slurm_job=os.environ['SLURM_JOB_ID'],
                  training_jobs=RUNS, warmup_forwards_per_model=warmups, shared_frame_seed=seed,
                  visualization='nearest opaque voxel' if surface else 'maximum intensity projection',
                  timing_scope='Synchronized complete model forward with input on GPU; alternating run order; excluding rendering and transfers')
    for backend in models:
        times = np.array([r[f'{backend}_ms'] for r in rows])
        report[backend] = dict(mean_ms=float(times.mean()), median_ms=float(np.median(times)),
                               p95_ms=float(np.percentile(times, 95)), forward_seconds=float(times.sum() / 1000),
                               fps=float(1000 / times.mean()), occupied_rgb_mse=float(np.mean([r[f'{backend}_occupied_rgb_mse'] for r in rows])),
                               max_composite_error=max(r[f'{backend}_composite_max_abs_error'] for r in rows))
    report['dense_over_sparse_median'] = report['dense']['median_ms'] / report['sparse']['median_ms']
    (output / 'benchmark.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=int, default=3)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--ffmpeg', type=Path, help='Run visual inference with this FFmpeg binary')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--surface', action='store_true', help='Show depth-tested voxel surfaces on a light background')
    args = parser.parse_args()
    if args.ffmpeg is None:
        prepare_episode(args.episode, args.workers)
    else:
        benchmark_episode(args.episode, args.fps, args.ffmpeg, args.output, args.surface)
