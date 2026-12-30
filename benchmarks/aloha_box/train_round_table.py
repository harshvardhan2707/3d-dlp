"""Run the cde6803 trainer with local telemetry and independent held-out evaluation."""
import json
import math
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

from episode_reconstruction import require_slurm
from train import ROOT, gpu_metadata, monitor_gpu, write_json, log

BASE = ROOT / 'runs/rgbd_round_table'
SOURCE = BASE / 'source'
SEED = 42


@torch.no_grad()
def score(model, dataset, out, label):
    from eval.eval_vox import compute_masked_color_psnr, compute_occupancy_iou
    rows = []
    model.eval()
    with torch.random.fork_rng(devices=[0]):
        for i in range(len(dataset)):
            torch.manual_seed(SEED + i)
            x = dataset[i]['voxels'].cuda()
            pred = model(x[None], deterministic=True, warmup=False, with_loss=False)
            y = pred['rec'][0]
            on = pred['obj_on'].flatten()
            mask = x.square().sum(0).sqrt() > .1
            rows.append(dict(name=dataset.items[i][1], masked_psnr=compute_masked_color_psnr(x, y),
                             iou=compute_occupancy_iou(x, y), active_05=int((on>=.5).sum()),
                             active_09=int((on>=.9).sum()), target_rgb=float(x[:,mask].mean()),
                             predicted_rgb=float(y[:,mask].mean())))
            if i in (0, len(dataset)//2, len(dataset)-1):
                torch.save(dict(target=x.cpu(), prediction=y.cpu(), presence=on.cpu()),
                           out / f'{label}_{rows[-1]["name"]}.pt')
    means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != 'name'}
    write_json(out / f'{label}_test.json', dict(mean=means, examples=rows))
    log(f'{label} deterministic test ({len(rows)} files) {means}')
    model.train()
    return means


def run(batch_size, out):
    sys.path.insert(0, str(SOURCE))
    os.chdir(SOURCE)
    import train_dlp_voxel as native
    from tqdm import tqdm
    from utils.log_utils import _rng_state_load
    assert Path(native.__file__).resolve().parent == SOURCE
    config = json.loads((SOURCE/'configs/experiments/rgb/round_table.json').read_text())
    config.update(root=str(ROOT/'data/voxel_cache/round_table_augmented'), batch_size=batch_size)
    write_json(out/'config.json', config)
    datasets = {s: native.get_point_cloud_dataset(config['ds'], config['root'], mode=s)
                for s in ('train','val','test')}
    splits = {s: [r[1] for r in ds.items] for s,ds in datasets.items()}
    names = sum(splits.values(), [])
    assert len(set(names)) == len(names) == 384
    assert {s[:8] for s in names} == {f'scene_{i:02d}' for i in range(9,13)}
    write_json(out/'splits.json', splits)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    saves = out/'saves'
    saves.mkdir(exist_ok=True)
    history = []
    start = 0
    if (saves/'last.pt').exists():
        saved = torch.load(saves/'last.pt', map_location='cpu', weights_only=False)
        history = saved['extra']['history']
        assert saved['extra']['config'] == config and saved['extra']['splits'] == splits
        start = saved['epoch']+1
        assert start == len(history)
    launch = dict(config, start_epoch=start)
    if out.parent.name.startswith('preflight'):
        launch['num_epochs'] = 2
    state = dict(steps=0, best_train=min((row['training']['loss'] for row in history),default=float('inf')))
    original_adam = native.optim.Adam
    original_eval = native.evaluate_validation_voxel
    original_build = native.build_epoch_log
    original_dlp = native.DLP

    def construct(*args, **kwargs):
        model = original_dlp(*args, **kwargs)
        state['model'] = model
        prior = model.prior_module
        log(f'Historical prior {prior.prior_mode}, settings {prior.keep_top}, {prior.sample_m}, {prior.iters}')
        return model

    def adam(params, **kwargs):
        opt = original_adam(params, **kwargs)
        state['optimizer'] = opt
        if start:
            from train_all import restore_projection
            model = state['model']
            restore_projection(model, saved['model'], 'cuda')
            model.load_state_dict(saved['model'], strict=True)
            opt.load_state_dict(saved['optimizer'])
            _rng_state_load(saved['rng_state'])
        def count(*_):
            state['steps'] += 1
            if state['steps'] in (1,2):
                log(f'Adam step {state["steps"]} successful, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB')
        opt.register_step_post_hook(count)
        return opt

    def progress(iterable, **kwargs):
        torch.cuda.reset_peak_memory_stats()
        state.update(t0=time.monotonic(), steps=0)
        return tqdm(iterable, mininterval=15, **kwargs)

    def record(epoch, means):
        assert state['steps'] == math.ceil(len(splits['train'])/batch_size)
        if not math.isfinite(means['loss']):
            raise FloatingPointError('Non-finite training loss')
        state.update(training=means, seconds=time.monotonic()-state['t0'],
                     peak_mib=torch.cuda.max_memory_allocated()/2**20)
        return original_build(epoch, means)

    def validate(**kwargs):
        kwargs['save_visuals'] = False
        result = original_eval(**kwargs)
        epoch = kwargs['epoch'] + 1
        model = kwargs['model']
        assert epoch == len(history)+1 and math.isfinite(result['masked_color_psnr'])
        best_val = result['masked_color_psnr'] > max(
            (r['validation']['masked_color_psnr'] for r in history), default=-float('inf'))
        history.append(dict(epoch=epoch, steps=state['steps'], train_seconds=state['seconds'],
                            peak_train_mib=state['peak_mib'], training=state['training'],
                            validation=result, job=os.environ['SLURM_JOB_ID']))
        temp = saves/'pending.pt'
        native.save_checkpoint(str(temp), model, state['optimizer'], None, epoch-1,
                               state['best_train'], extra=dict(history=history, config=config, splits=splits))
        temp.replace(saves/'last.pt')
        for name, keep in [('best_val',best_val),('epoch_015',epoch==15),('epoch_100',epoch==100)]:
            if keep:
                link = saves/(name+'.tmp')
                link.unlink(missing_ok=True)
                os.link(saves/'last.pt',link)
                link.replace(saves/(name+'.pt'))
        write_json(out/'epochs.json',history)
        log(f'Epoch {epoch}/100, {state["steps"]} steps, {state["seconds"]:.1f}s training, '
            f'validation {result["masked_color_psnr"]:.3f} dB, IoU {result["occ_iou"]:.4f}')
        if epoch == 15:
            score(model, datasets['test'], out, 'epoch_015')
        return result

    def save(path, model, optimizer, scheduler, epoch, best_metric, extra=None):
        if Path(path).name=='best.pt':
            if best_metric >= state['best_train']:
                return path
            state['best_train'] = best_metric
        return save_checkpoint(path,model,optimizer,scheduler,epoch,best_metric,extra)

    save_checkpoint = native.save_checkpoint
    native.get_config = lambda _: launch
    native.DLP = construct
    from types import SimpleNamespace
    native.optim = SimpleNamespace(Adam=adam)
    native.prepare_logdir = lambda **kwargs: str(out)
    native.save_code_backup = lambda *args, **kwargs: str(SOURCE)
    native.tqdm = progress
    native.build_epoch_log = record
    native.evaluate_validation_voxel = validate
    native.save_checkpoint = save
    native.log_rgb_voxels = lambda **kwargs: None
    native.plot_loss_curves = lambda **kwargs: None
    native.wandb.Image = lambda *args, **kwargs: None
    native.DataLoader = lambda ds, **kw: DataLoader(ds, **{**kw,'num_workers':2})
    model = native.train_dlp_pc()
    if out.parent.name.startswith('preflight'):
        assert len(history) == 2
        log(f'Preflight passed warmup and normal epochs at batch size {batch_size}')
        return
    assert len(history) == config['num_epochs'] == 100
    summary = {}
    for key in ('epoch_100','best_val','best'):
        check = torch.load(saves/(key+'.pt'), map_location='cpu', weights_only=False)
        model.load_state_dict(check['model'], strict=True)
        summary[key] = dict(epoch=check['epoch']+1, **score(model,datasets['test'],out,key))
    write_json(out/'summary.json',summary)


if __name__ == '__main__':
    require_slurm()
    batch_size = int(sys.argv[1])
    out = BASE / sys.argv[2] / f'batch{batch_size}'
    out.mkdir(parents=True, exist_ok=True)
    signal.alarm(150)
    assert torch.cuda.device_count()==1
    torch.ones(1,device='cuda').item()
    signal.alarm(0)
    hardware = gpu_metadata()
    job = os.environ['SLURM_JOB_ID']
    log(f'Job {job} on {os.uname().nodename}, batch {batch_size}, GPU {hardware}')
    write_json(out/f'hardware_{job}.json',hardware)
    stop = threading.Event()
    t = threading.Thread(target=monitor_gpu,args=(hardware['uuid'],out/f'gpu_{job}.csv',stop),daemon=True)
    t.start()
    try:
        run(batch_size, out)
    except torch.cuda.OutOfMemoryError as error:
        log(f'CUDA out of memory at batch {batch_size}: {error}')
        if (out/'epochs.json').exists() and len(json.loads((out/'epochs.json').read_text())) >= 2:
            raise
        sys.exit(42)
    finally:
        stop.set()
        t.join(timeout=3)
