"""Render matched RGB-D-SD-v2 foreground, background, and particles."""

import json

import numpy as np
import torch

from episode_reconstruction import SurfaceView, model_outputs, render_frame, require_slurm
from render_reconstructions import load_model
from train import ROOT, write_json
from train_all import PackedAloha
from eval.eval_vox import compute_masked_color_psnr, compute_occupancy_iou


@torch.no_grad()
def main():
    require_slurm()
    import cv2

    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    run = ROOT / 'runs/rgbd_sd_v2'
    config = json.loads((run / 'dense/config.json').read_text())
    cache = ROOT / config['voxel_cache']
    manifest = json.loads((cache / 'manifest.json').read_text())
    view = SurfaceView(manifest['grid'], [[-1] * 3, [1] * 3])
    models = {name: load_model(name, run / name, config) for name in ('dense', 'sparse')}
    rendered = []
    for split, indexes in (('train', (38,)), ('test', (0, 38, 76))):
        dataset = PackedAloha(cache, split, manifest)
        for index in indexes:
            rgb, occupancy, ids = dataset[index]
            _, scene, augmentation = ids.tolist()
            target = rgb.unsqueeze(0).cuda()
            mask = occupancy.cuda()
            metrics, results = {}, {}
            for name, model in models.items():
                torch.manual_seed(config['seed'])
                out = model(target, deterministic=True, with_loss=False)
                data = model_outputs(out, target, mask)
                on = out['obj_on'].flatten().cpu().numpy()
                data['selected'] = data['selected'][on[data['selected']] >= .5]
                count = int(np.count_nonzero(on >= .5))
                data['label'] = f'{name.capitalize()} encoder  /  {count} of {len(on)} foreground slots active'
                results[name] = data
                metrics[name] = dict(masked_psnr_db=compute_masked_color_psnr(target[0], out['rec_rgb'][0]),
                                     occupancy_iou=compute_occupancy_iou(target[0], out['rec_rgb'][0]),
                                     foreground_weights=on.tolist(), occupied_mse=data['occupied_mse'],
                                     composition_max_error=data['composite_error'])
            pixels = render_frame(view, rgb.numpy(), results, scene, augmentation, manifest['augmentations_per_scene'],
                                  occupancy.numpy(), heading=f'RGB-D-SD-v2  /  {split.capitalize()} source scene {scene}',
                                  epoch_label=f'Epoch {config["epochs"]}', frame_label='Aug.',
                                  particle_caption='Circles mark up to six active centers (weight >= 0.5). '
                                                   'Outlines show up to three patch extents.')
            path = run / f'{split}_scene{scene:02d}_aug{augmentation:03d}_particles.png'
            if not cv2.imwrite(str(path), pixels):
                raise OSError(f'Could not write {path}')
            rendered.append(dict(split=split, scene=scene, augmentation=augmentation, image=path.name, **metrics))
            print(path, flush=True)
    write_json(run / 'particle_visualizations.json', rendered)


if __name__ == '__main__':
    main()
