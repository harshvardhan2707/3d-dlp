"""Inspect real Cloth inputs and render both Cloth debug checkpoints on one held-out episode."""

import argparse
import base64
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from episode_reconstruction import ROOT, SurfaceView, model_outputs, render_frame, require_slurm


FULL_CACHE = ROOT / 'data' / 'voxel_cache' / 'aloha_rgb64_full'
RUNS = ROOT / 'runs' / 'aloha_cloth_debug'
OUTPUT = ROOT / 'examples' / 'cloth_folding' / 'debug'


def episode_reference(episode):
    from train_all import PackedAloha

    manifest = json.loads((FULL_CACHE / 'manifest.json').read_text())
    records = [row for row in manifest['splits']['val']['episodes']
               if row['task'] == 'cloth' and row['episode'] == episode]
    if len(records) != 1:
        raise ValueError(f'Cloth episode {episode} is not in the held-out split')
    sample_manifest = dict(grid=manifest['grid'], task_order=['cloth'], splits={'val': {'episodes': records}})
    return PackedAloha(FULL_CACHE, 'val', sample_manifest), SurfaceView(manifest['grid'], manifest['bounds_xyz']['cloth'])


@contextmanager
def video_writer(path, width, height, ffmpeg):
    temporary = path.with_suffix('.tmp.mp4')
    cmd = [str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s', f'{width}x{height}', '-r', '15', '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast',
           '-crf', '20', '-threads', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        yield process.stdin
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f'Video encoding failed for {path}')
    temporary.replace(path)


def input_preview(episode, dataset, view, output, ffmpeg):
    from prepare import h5video
    from prepare_all import download

    source = json.loads((ROOT / 'logs' / 'aloha_all_source_manifest.json').read_text())
    entry = next(entry for entry in source['tasks']['cloth']['files']
                 if Path(entry['path']).stem == f'episode_{episode}')
    url = f'https://huggingface.co/datasets/{source["repository"]}/resolve/{source["revision"]}'
    image_size = 448
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_color = (54, 45, 34)
    with TemporaryDirectory(prefix='aloha-cloth-preview-') as work:
        raw_path = Path(work) / f'episode_{episode}.hdf5'
        download(raw_path, entry, url)
        with h5video.File(raw_path, 'r') as raw, video_writer(output / 'ground_truth.mp4', 1000, 566, ffmpeg) as video:
            camera = min(int(camera) for camera in raw.attrs['cam_ids'])
            camera_rgb = raw[f'img/camera_{camera}/rgb_in_ir']
            assert camera_rgb.shape[0] == len(dataset)
            for frame in range(len(dataset)):
                encoded = camera_rgb[frame]
                source_rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if source_rgb is None:
                    raise ValueError(f'Unreadable camera frame {frame}')
                rgb, mask, _ = dataset[frame]
                surface, _, _ = view.image(rgb.numpy(), mask.numpy())
                shape = source_rgb.shape[:2]
                size = tuple(round(k * image_size / max(shape)) for k in reversed(shape))
                source_rgb = cv2.resize(source_rgb, size, interpolation=cv2.INTER_AREA)
                canvas = np.full((566, 1000, 3), (248, 247, 246), dtype=np.uint8)
                cv2.putText(canvas, f'ALOHA Cloth folding / Held-out episode {episode}', (30, 40), font,
                            .85, text_color, 2, cv2.LINE_AA)
                cv2.putText(canvas, f'Frame {frame + 1:03d} / {len(dataset)}', (805, 39), font, .52,
                            text_color, 1, cv2.LINE_AA)
                cv2.putText(canvas, f'Recorded RGB / camera {camera}', (30, 80), font, .60, text_color, 1, cv2.LINE_AA)
                cv2.putText(canvas, 'Observed RGB voxels / oblique view', (522, 80), font, .60, text_color, 1, cv2.LINE_AA)
                canvas[88:536, 30:478] = 255
                x = 30 + (image_size - size[0]) // 2
                y = 88 + (image_size - size[1]) // 2
                canvas[y:y + size[1], x:x + size[0]] = source_rgb
                canvas[88:536, 522:970] = cv2.resize((surface[..., ::-1] * 255).round().astype(np.uint8),
                                                      (image_size, image_size), interpolation=cv2.INTER_NEAREST)
                video.write(canvas.tobytes())
                if frame == len(dataset) // 2 and not cv2.imwrite(str(output / 'ground_truth_preview.png'), canvas):
                    raise OSError('Could not write ground-truth preview')
    print(f'Wrote all {len(dataset)} frames of recorded RGB and opaque ground-truth voxels.')


def evaluate(episode, dataset, view, output, ffmpeg):
    import torch
    from render_reconstructions import load_model

    if torch.cuda.device_count() != 1:
        raise RuntimeError('Use exactly one Slurm-assigned GPU')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    models, selections = {}, {}
    expected_config = json.loads((RUNS / 'dense' / 'config.json').read_text())
    for backend in ('dense', 'sparse'):
        run = RUNS / backend
        config = json.loads((run / 'config.json').read_text())
        if config != expected_config:
            raise ValueError('The two saved training configurations differ')
        summary = json.loads((run / 'summary.json').read_text())
        if summary['status'] != 'complete':
            raise RuntimeError(f'{backend} training has not completed')
        selections[backend] = summary['best_validation']
        epoch = selections[backend]['epoch']
        models[backend] = load_model(backend, run, config, 'best.pt', epoch)
    rows = []
    with torch.no_grad(), video_writer(output / 'reconstruction.mp4', 1320, 706, ffmpeg) as video:
        for frame in range(len(dataset)):
            rgb, occupied, _ = dataset[frame]
            x, mask = rgb.unsqueeze(0).cuda(), occupied.cuda()
            results = {}
            row = dict(frame=frame)
            for backend, model in models.items():
                torch.manual_seed(config['seed'])
                out = model(x, deterministic=True, warmup=False, with_loss=False)
                rendered = model_outputs(out, x, mask)
                rendered['label'] = f'{backend.capitalize()} encoder / epoch {selections[backend]["epoch"]}'
                results[backend] = rendered
                weights = out['obj_on'].reshape(-1)
                predicted = out['rec_rgb'][0].square().sum(dim=0) >= SurfaceView.rgb_threshold ** 2
                overlap = (mask & predicted).sum().item() / (mask | predicted).sum().item()
                row.update({f'{backend}_proposals': out['kp_p'].reshape(-1, 3).shape[0],
                            f'{backend}_slots': int(weights.numel()),
                            f'{backend}_activity_ge_0_5': int((weights >= .5).sum().item()),
                            f'{backend}_activity_sum': float(weights.sum().item()),
                            f'{backend}_occupied_rgb_mse': rendered['occupied_mse'],
                            f'{backend}_occupancy_iou': overlap})
                del out
            rows.append(row)
            canvas = render_frame(view, rgb.numpy(), results, episode, frame, len(dataset), occupancy=occupied.numpy(),
                                  task_name='Cloth folding', epoch_label='Best checkpoints')
            video.write(canvas.tobytes())
            if frame in (0, len(dataset) // 2, len(dataset) - 1):
                if not cv2.imwrite(str(output / f'reconstruction_{frame:03d}.png'), canvas):
                    raise OSError(f'Could not write preview for frame {frame}')
            if (frame + 1) % 50 == 0:
                print(f'Rendered {frame + 1}/{len(dataset)} frames', flush=True)
    with (output / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    means = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != 'frame'}
    report = dict(episode=episode, frames=len(rows), job=os.environ['SLURM_JOB_ID'], best_checkpoints=selections,
                  foreground_gate_cutoff=.5, voxel_rgb_magnitude_cutoff=SurfaceView.rgb_threshold, means=means)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    video = base64.b64encode((output / 'reconstruction.mp4').read_bytes()).decode('ascii')
    preview = base64.b64encode((output / f'reconstruction_{len(dataset) // 2:03d}.png').read_bytes()).decode('ascii')
    (output / 'watch_reconstruction.html').write_text(f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ALOHA Cloth folding · Held-out episode {episode}</title>
<body style="max-width:1320px;margin:24px auto;padding:0 16px;font:16px system-ui;color:#202a36;background:#f6f8fa">
<h1>ALOHA Cloth folding · Held-out episode {episode}</h1>
<p>{len(dataset)} frames · Dense encoder above sparse encoder</p>
<video controls playsinline preload="metadata" style="display:block;width:100%;background:white"
       poster="data:image/png;base64,{preview}">
<source src="data:video/mp4;base64,{video}" type="video/mp4">
</video>
<p><a href="reconstruction.mp4" download>Download MP4</a></p></body></html>''')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', type=Path, required=True)
    parser.add_argument('--episode', type=int, default=48)
    parser.add_argument('--input-only', action='store_true')
    args = parser.parse_args()
    require_slurm()
    cv2.setNumThreads(1)
    dataset, view = episode_reference(args.episode)
    output = OUTPUT / f'episode_{args.episode}'
    output.mkdir(exist_ok=True, parents=True)
    fn = input_preview if args.input_only else evaluate
    fn(args.episode, dataset, view, output, args.ffmpeg)
