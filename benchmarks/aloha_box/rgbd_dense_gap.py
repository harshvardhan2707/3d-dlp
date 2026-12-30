"""Diagnose the frozen dense RGB-D-SD-v2 checkpoint on the original splits."""
import json
import os
import signal
import statistics
import sys
from collections import Counter

import torch
from train_rgbd_sd_v2_native import ROOT, require_slurm, restore_projection, split_inventory, write_json


def average(rows):
    return {k: statistics.mean(r[k] for r in rows) for k in rows[0] if k != 'name'}


@torch.enable_grad()
def loss_controls(model, saved, datasets, config, out):
    """Short continuations from the same checkpoint with matched optimizer and batches."""
    from eval.eval_vox import compute_masked_color_psnr as psnr, compute_occupancy_iou as iou
    from torch.utils.data import DataLoader, Subset

    seed = config['seed']
    order = torch.randperm(len(datasets['train']), generator=torch.Generator().manual_seed(seed))[:96]
    train = DataLoader(Subset(datasets['train'], order.tolist()), batch_size=2)
    val = DataLoader(datasets['val'], batch_size=4)
    results = dict(train_indices=order.tolist(), steps=len(train), batch_size=2, val_size=len(val.dataset))
    # The release creates an unused 4-to-4 output projector after Adam is built.
    params = [p for name, p in model.named_parameters() if 'cnn_out_proj' not in name]
    for arm in ('released', 'weak_regularizers', 'occupied_rgb'):
        model.load_state_dict(saved['model'], strict=True)
        optimizer = torch.optim.Adam(params)
        optimizer.load_state_dict(saved['optimizer'])
        model.train()
        torch.manual_seed(seed)
        div = 64 if arm == 'weak_regularizers' else 1
        losses = []
        for batch in train:
            x = batch['voxels'].cuda()
            mask = batch['fg_mask'].cuda()
            optimizer.zero_grad(set_to_none=True)
            pred = model(x, with_loss=True, gt_occ_mask=mask, beta_rec=config['beta_rec'],
                         beta_kl=config['beta_kl']/div, beta_obj=config['beta_obj']/div,
                         kl_balance=config['kl_balance'])
            loss = pred['loss_dict']['loss']
            if arm == 'occupied_rgb':
                # Increase the occupied RGB coefficient from 1.5 to 30.
                err = (pred['rec'] - x).square() * mask[:, None]
                loss = loss + 28.5 * err.flatten(1).sum(1).mean() / x.shape[2]
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            del pred, loss
        model.eval()
        torch.manual_seed(seed)
        rows = []
        with torch.no_grad():
            for batch in val:
                x = batch['voxels'].cuda()
                pred = model(x, deterministic=True, with_loss=False)['rec']
                for a, b in zip(x, pred):
                    gt = a.square().sum(0).sqrt() > .1
                    support = b.square().sum(0).sqrt() > .1
                    joint = (gt & support).sum()
                    rows.append(dict(psnr=psnr(a,b), iou=iou(a,b), target=float(a[:,gt].mean()),
                                     predicted=float(b[:,gt].mean()), recall=float(joint/gt.sum()),
                                     precision=float(joint/support.sum().clamp_min(1))))
        results[arm] = dict(validation=average(rows), train_losses=losses)
        print(arm, average(rows), flush=True)
        write_json(out / 'controls.json', results)


@torch.no_grad()
def main():
    require_slurm()
    signal.alarm(150)
    print(torch.cuda.get_device_name(), flush=True)
    torch.ones(1, device='cuda').item()
    signal.alarm(0)
    run = ROOT / 'runs/rgbd_sd_v2_native/batch8'
    out = run / ('dense_gap_' + os.environ['SLURM_JOB_ID'])
    out.mkdir(exist_ok=True)
    source = run.parent / 'source/dense'
    sys.path.insert(0, str(source))
    os.chdir(source)
    import train_dlp_voxel as native
    from eval.eval_vox import compute_masked_color_psnr as psnr, compute_occupancy_iou as iou
    config = json.loads((run / 'dense/config.json').read_text())
    datasets, names = split_inventory(config, native)
    assert names == json.loads((run / 'splits.json').read_text())
    native.get_config = lambda _: dict(config, num_epochs=0)
    native.prepare_logdir = lambda **kw: str(out)
    native.save_code_backup = lambda *args, **kwargs: str(source)
    model = native.train_dlp_pc()
    saved = torch.load(run / 'dense/saves/epoch_015.pt', map_location='cpu', weights_only=False, mmap=True)
    assert saved['epoch'] == 14
    restore_projection(model, saved['model'], 'cuda')
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    km = model.prior_module.rgb_km
    original = (km.keep_top, km.sample_m, km.iters)
    result = dict(kmeans=original, scale_center=float(model.mu_scale_prior.sigmoid()),
                  scale_std=float((model.logvar_scale_p / 2).exp()),
                  projection_shape=list(model.decoder_module.particle_dec.cnn_out_proj.weight.shape))
    print(result, flush=True)
    if sys.argv[1:] == ['controls']:
        return loss_controls(model, saved, datasets, config, out)
    # Privileged reference: mean RGB per voxel of all TRAIN rearrangements of
    # each scan. No test data in the mean. This is not a learned baseline.
    templates, counts, train_indices = {}, Counter(), []
    for idx, name in enumerate(names['train']):
        scene = name[:8]
        x = datasets['train'][idx]['voxels'].cuda()
        if scene not in templates:
            templates[scene] = torch.zeros_like(x)
        templates[scene] += x
        counts[scene] += 1
        if counts[scene] <= 10:
            train_indices.append(idx)
    for scene in templates:
        templates[scene] /= counts[scene]
    for split in ('train', 'val', 'test'):
        rows = []
        indices = train_indices if split == 'train' else range(len(names[split]))
        for idx in indices:
            name = names[split][idx]
            x = datasets[split][idx]['voxels'].cuda()
            torch.manual_seed(config['seed'] + idx)
            y = model(x[None], deterministic=True, with_loss=False)['rec'][0]
            # Match the evaluator's exact float32 boundary at magnitude 0.1.
            gt = x.square().sum(0).sqrt() > .1
            pred = y.square().sum(0).sqrt() > .1
            overlap = gt & pred
            e = (x - y)[:, gt]
            mse = e.square().mean()
            light = e.mean(0).square().mean()
            missed = (x - y)[:, gt & ~pred].square().sum()
            direct = float(-10 * mse.log10())
            assert abs(direct - psnr(x, y)) < 1e-4, (name, direct, psnr(x, y))
            row = dict(name=name, psnr=psnr(x, y), iou=iou(x, y), occupied=float(gt.float().mean()),
                       recall=float(overlap.sum()/gt.sum()), precision=float(overlap.sum()/pred.sum().clamp_min(1)),
                       masked_mse=float(mse), brightness_mse=float(light), chroma_mse=float(mse-light),
                       missed_mse=float(missed/e.numel()), brightness_bias=float(e.mean()),
                       nonzero_psnr=float(-10*(x-y)[:, x.sum(0)>0].square().mean().log10()))
            if split != 'train':
                template = templates[name[:8]]
                row.update(template_psnr=psnr(x, template), template_iou=iou(x, template))
            if split == 'val':
                # Inference sensitivity only. The model was trained with original counts.
                km.keep_top, km.sample_m, km.iters = 4000, 2048, 5
                torch.manual_seed(config['seed'] + idx)
                alt = model(x[None], deterministic=True, with_loss=False)['rec'][0]
                km.keep_top, km.sample_m, km.iters = original
                row.update(small_prior_psnr=psnr(x, alt), small_prior_iou=iou(x, alt))
            rows.append(row)
        means = average(rows)
        result[split] = dict(n=len(rows), mean=means,
                             by_scan={s: average([r for r in rows if r['name'].startswith(s)]) for s in templates},
                             examples=rows)
        print(split, len(rows), means, flush=True)
        write_json(out / 'metrics.json', result)


if __name__ == '__main__':
    main()
