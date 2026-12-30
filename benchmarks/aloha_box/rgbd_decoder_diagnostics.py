"""Audit RGB output and test decoder changes without editing the released snapshots."""

import statistics

import numpy as np
import torch

from episode_reconstruction import SurfaceView
from train import write_json


def apply_decoder_variant(model, variant):
    if variant == 'released':
        return
    decoder = model.decoder_module
    stock_mix = decoder.composite_rgb

    def opacity_mix(alpha, rgb, obj_on):
        gated, background, foreground, depth = stock_mix(alpha, rgb, obj_on)
        return gated, background, (1 - background) * foreground, depth

    decoder.composite_rgb = opacity_mix
    if variant != 'local_rgba':
        return

    from utils.util_func import spatial_transform

    def decode_local(z_kp, z_features, z_scale=None, translation=None, z_ctx=None):
        batch, particles = z_kp.shape[:2]
        raw = decoder.particle_dec(z_features, context=z_ctx)
        logits = raw.reshape(batch, particles, *raw.shape[1:])
        alpha = raw[:, :1].sigmoid()
        color = raw[:, 1:1 + decoder.cdim]
        color = color.tanh() if decoder.normalize_rgb else color.sigmoid()
        rgba = torch.cat((alpha, color), dim=1)
        edge = decoder.feature_map_size
        scales = (torch.full_like(z_kp, raw.shape[-1] / edge) if z_scale is None else z_scale.sigmoid())
        canvas = spatial_transform(rgba, z_kp.reshape(-1, 3), scales.reshape(-1, 3),
                                   (batch * particles, rgba.shape[1], edge, edge, edge),
                                   inverse=True, padding_mode='zeros')
        canvas = canvas.reshape(batch, particles, *canvas.shape[1:])
        return logits, canvas[:, :, :1], canvas[:, :, 1:], None

    decoder.decode_rgb_unified = decode_local


def alpha_outside_glimpses(output):
    alpha = output['alpha_masks'][0, :, 0]
    positions = output['z'].reshape(-1, 3)
    scales = output['z_scale'].reshape(-1, 3).sigmoid()
    grid = (torch.arange(alpha.shape[-1], device=alpha.device) + .5) * (2 / alpha.shape[-1]) - 1
    inside = (grid[None, None] - positions[:, :, None]).abs() <= scales[:, :, None]
    support = inside[:, 2, :, None, None] & inside[:, 1, None, :, None] & inside[:, 0, None, None, :]
    return float(alpha[~support].sum() / alpha.sum().clamp_min(1e-9))


@torch.no_grad()
def audit_brightness(model, dataset, epoch, seed, out):
    from eval.eval_vox import compute_masked_color_psnr, compute_occupancy_iou
    import matplotlib.pyplot as plt

    model.eval()
    view = SurfaceView(64, [[-1] * 3, [1] * 3])
    device = next(model.parameters()).device
    pictured = {0, len(dataset) // 2, len(dataset) - 1}
    rows = []
    for index in range(len(dataset)):
        rgb = dataset[index]['voxels'].to(device)
        torch.manual_seed(seed + index)
        output = model(rgb.unsqueeze(0), deterministic=True, with_loss=False)
        original = output['rec_rgb'][0]
        foreground = output['dec_objects'][0]
        mask_bg = output['bg_mask'][0]
        background = mask_bg * output['bg_rgb'][0]
        if not torch.allclose(original, foreground + background):
            raise ValueError('Expected the released RGB compositor')
        corrected = background + (1 - mask_bg) * foreground
        target_mask = rgb.square().sum(0) > .1**2
        pred_mask = original.square().sum(0) > .1**2
        joint = target_mask & pred_mask
        stats = dict(scene=dataset.items[index][1], target_mean=float(rgb[:, target_mask].mean()),
                     original_mean_at_target=float(original[:, target_mask].mean()),
                     corrected_mean_at_target=float(corrected[:, target_mask].mean()),
                     original_psnr=compute_masked_color_psnr(rgb, original),
                     original_iou=compute_occupancy_iou(rgb, original),
                     corrected_psnr=compute_masked_color_psnr(rgb, corrected),
                     corrected_iou=compute_occupancy_iou(rgb, corrected),
                     mean_background_weight_at_target=float(mask_bg[:, target_mask].mean()),
                     fraction_original_above_rgb_range=float((original > 1).float().mean()))
        if joint.any():
            stats.update(target_mean_at_overlap=float(rgb[:, joint].mean()),
                         original_mean_at_overlap=float(original[:, joint].mean()))
        if index in pictured:
            target = rgb.cpu().numpy()
            predicted = original.cpu().numpy()
            correct = corrected.cpu().numpy()
            gt_support = target_mask.cpu().numpy()
            gt_img, _, gt_valid = view.image(target, gt_support)
            pred_img, _, pred_valid = view.image(predicted)
            stats.update(outside_particle_glimpse_alpha_fraction=alpha_outside_glimpses(output),
                         target_visible_mean=float(gt_img[gt_valid].mean()),
                         original_visible_mean=float(pred_img[pred_valid].mean()))
            figure, axes = plt.subplots(1, 4, figsize=(10, 2.8))
            panels = (('Input', gt_img), ('Released prediction', pred_img),
                      ('Prediction at input voxels', view.image(predicted, gt_support)[0]),
                      ('Opacity factor only', view.image(correct)[0]))
            for ax, (title, image) in zip(axes, panels):
                ax.imshow(image, interpolation='nearest')
                ax.set_title(title, fontsize=10)
                ax.set_axis_off()
            figure.suptitle(f'{out.name.capitalize()} · {stats["scene"]} · epoch {epoch}')
            figure.tight_layout()
            figure.savefig(out / f'{stats["scene"]}_brightness.png', dpi=150)
            plt.close(figure)
        rows.append(stats)
    mean_fields = set.intersection(*(set(row) for row in rows)) - {'scene'}
    means = {key: statistics.mean(row[key] for row in rows) for key in sorted(mean_fields)}
    write_json(out / 'brightness_audit.json', dict(epoch=epoch, test_count=len(rows), mean=means, examples=rows))
