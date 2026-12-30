"""Run the released 3D-DLP trainer and capture validation and test artifacts."""

import argparse
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import random
import signal
import sys
import threading
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from episode_reconstruction import SurfaceView, model_outputs, render_frame, require_slurm
from rgbd_decoder_diagnostics import apply_decoder_variant, audit_brightness
from train import ROOT, gpu_metadata, log, monitor_gpu, write_json
from train_all import restore_projection


def split_inventory(config, native):
    datasets = {
        split: native.get_point_cloud_dataset(config['ds'], config['root'], mode=split, tasks=config['tasks'])
        for split in ('train', 'val', 'test')
    }
    names = {split: [row[1] for row in dataset.items] for split, dataset in datasets.items()}
    combined = [name for items in names.values() for name in items]
    count = json.loads((Path(config['root']) / 'manifest.json').read_text())['count']
    if len(combined) != count or len(set(combined)) != count:
        raise ValueError('Released loader splits do not partition the prepared voxel cache')
    log('Released dataset split sizes ' + str({key: len(items) for key, items in names.items()}))
    return datasets, names


@torch.no_grad()
def save_reconstructions(model, dataset, config, kind, out):
    import cv2

    cv2.setNumThreads(1)
    view = SurfaceView(64, [[-1] * 3, [1] * 3])
    panels = {}
    model.eval()
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        example = dataset[index]
        rgb, mask = example['voxels'], example['fg_mask']
        target = rgb.unsqueeze(0).cuda()
        torch.manual_seed(config['seed'] + index)
        prediction = model(target, deterministic=True, with_loss=False)
        data = model_outputs(prediction, target, mask.cuda())
        weights = prediction['obj_on'].flatten().cpu().numpy()
        data['selected'] = data['selected'][weights[data['selected']] >= .5]
        data['label'] = f'{out.name.capitalize()} / {(weights >= .5).sum()} of {len(weights)} foreground slots active'
        name = dataset.items[index][1]
        image = render_frame(view, rgb.numpy(), {out.name: data}, name, index, len(dataset), mask.numpy(),
                             heading=f'RGB-D-SD-v2 / {name}', epoch_label=kind, frame_label='Test sample',
                             particle_caption='Circles mark up to six active centers (weight >= 0.5).')
        # One encoder uses the first row of the shared renderer.
        image = np.concatenate((image[:362], image[642:]), axis=0)
        filename = f'{kind}_{name}.png'
        if not cv2.imwrite(str(out / filename), image):
            raise OSError(f'Unable to save {filename}')
        panels[name] = dict(image=filename, foreground_weights=weights.tolist())
    write_json(out / f'{kind}_reconstructions.json', panels)


def main(args):
    require_slurm()
    fit_one = args.fit_one_steps is not None
    if fit_one and (args.backend != 'dense' or args.smoke or args.fit_one_steps < 2):
        raise ValueError('The fit-one diagnostic requires the released dense trainer and at least two steps')
    if args.fit_one_objective != 'released' and not fit_one:
        raise ValueError('Alternative objectives are limited to the fit-one diagnostic')
    if args.decoder_variant != 'released' and not fit_one:
        raise ValueError('Decoder variants are limited to the fit-one diagnostic')
    if args.audit_rgb and (fit_one or args.smoke):
        raise ValueError('The RGB audit loads an existing trained checkpoint')
    if args.cpu_smoke and (not (args.smoke or fit_one or args.audit_rgb) or args.backend != 'dense'):
        raise ValueError('CPU smoke checks are limited to the released dense trainer')
    use_cuda = not args.cpu_smoke
    if use_cuda:
        log(f'Checking the Slurm GPU for {args.backend}')
        signal.alarm(150)
        try:
            if torch.cuda.device_count() != 1:
                raise RuntimeError('Exactly one Slurm GPU is required')
            torch.ones(1, device='cuda').item()
            log(f'CUDA initialized on {torch.cuda.get_device_name(0)}')
        finally:
            signal.alarm(0)
    base = args.run.resolve()
    source = (args.source_dir.resolve() if args.source_dir else base / 'source') / args.backend
    sys.path.insert(0, str(source))
    os.chdir(source)
    import plotly.graph_objects as go
    import train_dlp_voxel as native

    config = json.loads(args.config.read_text())
    config['root'] = str(ROOT / config['root'])
    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
    if args.epochs is not None:
        config['num_epochs'] = args.epochs
    if fit_one:
        config.update(batch_size=1, num_epochs=args.fit_one_steps)
    if args.cpu_smoke:
        config['device'] = 'cpu'
    if args.smoke_batch_size is not None:
        if not args.smoke or args.smoke_batch_size < 1:
            raise ValueError('A positive batch override is only available for smoke runs')
        config['batch_size'] = args.smoke_batch_size
    job = os.environ['SLURM_JOB_ID']
    run = base / f'smoke_{job}' if args.smoke else base
    if fit_one:
        run = base / f'fit_one_{job}'
        if args.decoder_variant != 'released':
            run = run.with_name(f'{run.name}_{args.decoder_variant}')
    if args.audit_rgb:
        run = base / 'rgb_audit'
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    out = run / args.backend
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(config['device'])
    segment = f'{job}_{os.environ.get("SLURM_RESTART_COUNT", "0")}'
    gpu = gpu_metadata() if use_cuda else None
    write_json(out / f'hardware_{segment}.json', gpu or {'name': 'CPU'})
    write_json(out / 'config.json', config)

    datasets, splits = split_inventory(config, native)
    if (run / 'splits.json').exists() and json.loads((run / 'splits.json').read_text()) != splits:
        raise ValueError('The two encoders must use identical released-loader splits')
    write_json(run / 'splits.json', splits)
    loaders = {name: DataLoader(datasets[name], batch_size=config['batch_size'], num_workers=4)
               for name in ('val', 'test')}
    if fit_one:
        sample_id = splits['train'][0]
        one = [datasets['train'][0]]
        native.get_point_cloud_dataset = lambda *_, **__: one
        native.DataLoader = lambda dataset, **kwargs: DataLoader(dataset, **{**kwargs, 'num_workers': 0})
        loaders['val'] = DataLoader(one, batch_size=1)
        log(f'Fit-one diagnostic uses {sample_id} for optimization and scoring')
    eval_args = {key: config[key] for key in ('beta_kl', 'beta_rec', 'beta_obj', 'kl_balance', 'recon_loss_type')}
    eval_args.update(save_visuals=False)

    checkpoint = out / 'saves' / 'last.pt'
    history = []
    launch = dict(config)
    if args.smoke:
        launch['num_epochs'] = 2
    if args.audit_rgb:
        launch['num_epochs'] = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
        if saved['extra']['config_sha256'] != digest:
            raise ValueError('Cannot resume with a different configuration')
        launch.update(start_epoch=saved['epoch'] + 1, load_model=True, pretrained_path=str(checkpoint))
        history = saved['extra']['history']
        del saved

    initial = run / 'initial_weights.pt'
    native_dlp = native.DLP
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    def construct(*positional, **keywords):
        model = native_dlp(*positional, **keywords)
        if not initial.exists():
            if args.backend != 'dense':
                raise RuntimeError('The released dense model must establish shared initial weights')
            pending = initial.with_suffix('.tmp')
            torch.save(model.state_dict(), pending)
            pending.replace(initial)
        model.load_state_dict(torch.load(initial, map_location='cpu', weights_only=True), strict=True)
        torch.manual_seed(seed)
        apply_decoder_variant(model, args.decoder_variant)
        if args.fit_one_objective != 'released':
            original_forward = model.forward

            def diagnostic_forward(*inputs, **options):
                outputs = original_forward(*inputs, **options)
                mask = options.get('gt_occ_mask')
                if mask is not None and options.get('with_loss'):
                    losses = outputs['loss_dict']
                    if args.fit_one_objective == 'balanced_rgb':
                        error = (outputs['rec_rgb'] - outputs['x']).square()
                        occupied = mask.unsqueeze(1).expand_as(error)
                        losses['loss'] = error[occupied].mean() + error[~occupied].mean()
                    else:
                        # The release divides its RGB reconstruction sum by the volume depth.
                        depth = outputs['rec_rgb'].shape[2]
                        weighted_chroma = config['beta_rec'] * config['lambda_color'] * losses['loss_color'] / depth
                        losses['loss'] = losses['loss'] - weighted_chroma
                return outputs

            model.forward = diagnostic_forward
        return model

    def evaluate(model, split, epoch):
        with torch.random.fork_rng(devices=[device.index] if use_cuda else []):
            torch.manual_seed(seed)
            batches = islice(loaders[split], 1) if args.smoke else loaders[split]
            result = native.evaluate_validation_voxel(model, batches, device, config, epoch, **eval_args)
        if not all(np.isfinite(value) for value in result.values()):
            raise FloatingPointError(f'Non-finite result for {split} at epoch {epoch}')
        return result

    actual_load = native.load_checkpoint
    actual_save = native.save_checkpoint
    actual_progress = native.tqdm
    epoch_started = None

    def resume(path, model, optimizer=None, scheduler=None, map_location='cpu'):
        if optimizer is not None:
            blob = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            restore_projection(model, blob['model'], device)
        return actual_load(path, model, optimizer, scheduler, map_location='cpu')

    def progress(*positional, **keywords):
        nonlocal epoch_started
        if isinstance(keywords.get('iterable'), DataLoader):
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            epoch_started = time.monotonic()
            keywords['mininterval'] = 10
            if args.smoke:
                keywords['iterable'] = islice(keywords['iterable'], 1)
                keywords['total'] = 1
        return actual_progress(*positional, **keywords)

    def save(path, model, optimizer, scheduler, epoch, best_metric, extra=None):
        path = Path(path)
        if path.name != 'last.pt':
            return str(path)
        epoch_number = epoch + 1
        if fit_one and epoch_number not in (1, args.fit_one_steps) and epoch_number % 16:
            return str(path)
        metrics = dict(epoch=epoch_number, train_seconds=time.monotonic() - epoch_started,
                       gpu_segment=segment)
        memory_log = ''
        if use_cuda:
            metrics.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
            memory_log = f', peak allocated {metrics["peak_allocated_mib"]:.0f} MiB'
        metrics['validation'] = evaluate(model, 'val', epoch_number)
        score = metrics['validation']['masked_color_psnr']
        best = score > max((row['validation']['masked_color_psnr'] for row in history), default=-float('inf'))
        history.append(metrics)
        pending = path.with_suffix('.tmp')
        payload = dict(history=history, config_sha256=digest)
        actual_save(str(pending), model, optimizer, scheduler, epoch, score, extra=payload)
        for filename, keep in (('best_val.pt', best), ('epoch_015.pt', epoch_number == 15)):
            if not keep:
                continue
            link = path.with_name('.' + filename)
            link.unlink(missing_ok=True)
            os.link(pending, link)
            link.replace(path.with_name(filename))
        pending.replace(path)
        write_json(out / 'epochs.json', history)
        log(f'{args.backend} epoch {epoch_number}/{launch["num_epochs"]}, train {metrics["train_seconds"]:.1f} s, '
            f'validation masked PSNR {score:.2f} dB, IoU {metrics["validation"]["occ_iou"]:.3f}{memory_log}')
        return str(path)

    native.DLP = construct
    native.get_config = lambda _: launch
    native.prepare_logdir = lambda **_: str(out)
    native.save_code_backup = lambda *_, **__: f'Released source snapshot {source}'
    native.log_rgb_voxels = lambda **_: go.Figure()
    native.load_checkpoint = resume
    native.save_checkpoint = save
    native.tqdm = progress
    stop = threading.Event()
    monitor = None
    if use_cuda:
        monitor = threading.Thread(target=monitor_gpu, args=(gpu['uuid'], out / f'gpu_{segment}.csv', stop), daemon=True)
        monitor.start()
    try:
        model = native.train_dlp_pc()
        if args.audit_rgb:
            path = base / args.backend / 'saves' / 'epoch_015.pt'
            saved = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            restore_projection(model, saved['model'], device)
            model.load_state_dict(saved['model'], strict=True)
            audit_brightness(model, datasets['test'], saved['epoch'] + 1, seed, out)
            log(f'{args.backend} RGB audit complete on {len(datasets["test"])} held-out examples')
            return
        if fit_one:
            if not history or history[-1]['epoch'] != args.fit_one_steps:
                raise ValueError('Fit-one diagnostic did not complete')
            write_json(run / 'fit_one.json', dict(sample=sample_id, backend=args.backend,
                                                objective=args.fit_one_objective, decoder=args.decoder_variant,
                                                milestones=history))
            return
        if len(history) != launch['num_epochs']:
            raise ValueError('Native training did not complete the configured epochs')
        if args.smoke:
            log(f'{args.backend} passed native warmup and ordinary training at batch {config["batch_size"]}')
            return
        results = {}
        for label, filename in (('paper_epoch_15', 'epoch_015.pt'), ('best_validation', 'best_val.pt')):
            saved = torch.load(checkpoint.with_name(filename), map_location='cpu', weights_only=False, mmap=True)
            restore_projection(model, saved['model'], device)
            model.load_state_dict(saved['model'], strict=True)
            epoch = saved['epoch'] + 1
            results[label] = dict(epoch=epoch, **evaluate(model, 'test', epoch))
            save_reconstructions(model, datasets['test'], config, label, out)
            log(f'{args.backend} {label} test results {results[label]}')
        write_json(out / 'test_metrics.json', results)
    finally:
        if monitor is not None:
            stop.set()
            monitor.join(timeout=3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--backend', choices=('dense', 'sparse'), required=True)
    parser.add_argument('--source-dir', type=Path)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--fit-one-steps', type=int)
    parser.add_argument('--fit-one-objective', choices=('released', 'balanced_rgb', 'no_chroma'), default='released')
    parser.add_argument('--decoder-variant', choices=('released', 'paper_mix', 'local_rgba'), default='released')
    parser.add_argument('--audit-rgb', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Train and validate one warmup and one ordinary batch')
    parser.add_argument('--smoke-batch-size', type=int)
    parser.add_argument('--cpu-smoke', action='store_true')
    main(parser.parse_args())
