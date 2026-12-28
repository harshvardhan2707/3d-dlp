"""Run one reproducible dense or sparse 3D-DLP experiment on GROGU."""
import argparse
import inspect
import json
import os
from pathlib import Path
import random
import socket
import sys
import tempfile
import threading
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.append('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages')

from datasets.experiment_data import load_split
from evaluate import evaluate
from modules import modules as networks
from modules.vision_modules import Encoder as SparseEncoder
from modules.vision_modules_dense import Encoder as DenseEncoder
from utils.experiment_log import gpu_metadata, log, monitor_gpu, write_json
from voxel_models import DLP

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def build(cfg):
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    # Both encoders start from the same dense initialization.
    networks.Encoder = DenseEncoder
    options = {k: v for k, v in cfg.items() if k in inspect.signature(DLP).parameters}
    options.update(cdim=cfg['ch'], image_size=64, timestep_horizon=1)
    model = DLP(**options)
    if cfg['backend'] == 'sparse':
        networks.Encoder = SparseEncoder
        sparse = DLP(**options)
        sparse.load_state_dict(model.state_dict(), strict=True)
        model = sparse
    prior = model.prior_module.rgb_km
    prior.clustering = cfg['clustering']
    prior.keep_top = cfg['keep_top']
    assert prior.paper_prior and prior.sample_m == 2048 and prior.iters == 5
    layers = sum(type(m).__name__ == 'SubMConv3d' for m in model.modules())
    assert bool(layers) == (cfg['backend'] == 'sparse')
    log(f"{cfg['backend']} / {prior.clustering}, {layers} SubMConv3d layers")

    def reset_posterior(module, inputs, output):
        torch.manual_seed(model.posterior_seed)

    prior.register_forward_hook(reset_posterior)
    return model.cuda()


def restore_projection(model, state, device):
    key = 'decoder_module.particle_dec.cnn_out_proj.weight'
    if key in state:
        weight = state[key]
        decoder = model.decoder_module.particle_dec
        decoder.cnn_out_proj = torch.nn.Conv3d(weight.shape[1], weight.shape[0], weight.shape[2:]).to(device)
        decoder._cnn_out_proj_inited = True


def update(model, optimizer, batch, cfg, step, epoch):
    x, mask, ids = batch
    x, mask = x.cuda(), mask.cuda()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    totals = {}
    micro = cfg['microbatch_size']
    objective = {k:cfg[k] for k in ('beta_rec','beta_kl','beta_obj','kl_balance','recon_loss_type')}
    for j in range(0, len(x), micro):
        offset = step * cfg['batch_size'] + j
        torch.manual_seed(cfg['seed'] + offset)
        model.posterior_seed = 300000 + offset
        part = slice(j, j+micro)
        weight = len(x[part]) / len(x)
        output = model(x[part], with_loss=True, warmup=epoch <= cfg['warmup_epoch'],
                       gt_occ_mask=mask[part], **objective)
        losses = output['loss_dict']
        if not torch.isfinite(losses['loss']):
            raise FloatingPointError(step)
        (losses['loss'] * weight).backward()
        for key in ('loss','loss_rec','loss_color','kl','obj_on_l1'):
            totals[key] = totals.get(key,0.) + float(losses[key].detach()) * weight
        del output, losses
    optimizer.step()
    torch.cuda.synchronize()
    return dict(step=step, epoch=epoch, seconds=time.monotonic()-started,
                frames=ids.tolist() if torch.is_tensor(ids) else list(ids),
                peak_mib=torch.cuda.max_memory_allocated()/2**20, **totals)


def run(cfg, folder, smoke, checkpoint):
    model = build(cfg)
    split = cfg.get('eval_split', 'val')
    val = load_split(cfg, split)

    def score(epoch):
        return evaluate(model, val, folder, epoch, cfg['microbatch_size'], smoke, split,
                        above_table=cfg['dataset'] == 'aloha')

    if checkpoint:
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        restore_projection(model, weights, 'cuda')
        model.load_state_dict(weights, strict=True)
        log(score(0))
        return
    train = load_split(cfg, 'train')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], betas=cfg['adam_betas'],
                                 eps=cfg['adam_eps'], weight_decay=cfg['weight_decay'])
    log(f'{len(train)} training frames, {len(val)} evaluation frames')
    step, history = 0, []
    last = folder/'last.pt'
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state['config'] != cfg:
            raise ValueError('Resume configuration changed')
        restore_projection(model, state['model'], 'cuda')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step, history = state['step'], state['history']
        del state
    elif cfg.get('init_weights'):
        weights = torch.load(cfg['init_weights'], map_location='cpu', weights_only=True)
        restore_projection(model, weights, 'cuda')
        model.load_state_dict(weights, strict=True)
        del weights
        log(score(0))
        (folder/'validation.json').replace(folder/'initial.json')
    for epoch in range(len(history)+1, cfg['num_epochs']+1):
        model.train()
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(cfg['seed']+epoch))
        loader = DataLoader(Subset(train, order.tolist()), batch_size=cfg['batch_size'])
        elapsed = 0.
        with (folder/'steps.jsonl').open('a', buffering=1) as stream:
            for batch_index, batch in enumerate(loader, start=1):
                step += 1
                row = update(model, optimizer, batch, cfg, step, epoch)
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                elapsed += row['seconds']
                if smoke or batch_index == cfg.get('steps_per_epoch'):
                    break
        stats = score(epoch)
        history.append(dict(**stats, step=step, train_seconds=elapsed))
        log(history[-1])
        write_json(folder/'history.json', history)
        if smoke:
            return
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=cfg,
                        step=step, history=history), folder/'last.tmp')
        (folder/'last.tmp').replace(last)
        if epoch == cfg['num_epochs']:
            torch.save(model.state_dict(), folder/f'epoch_{epoch:02}.pt')


def main():
    presets = json.loads((HERE/'configs/experiments.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=presets)
    parser.add_argument('backend', choices=['dense','sparse'])
    parser.add_argument('clustering', choices=['kmeans','emeans'])
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--eval-split', choices=['val', 'test'], default='val')
    parser.add_argument('--steps-per-epoch', type=int)
    parser.add_argument('--surface-intensity-weight', type=float, default=0.)
    parser.add_argument('--empty-rgb-weight', type=float, default=0.)
    parser.add_argument('--voxel-loss', action='store_true',
                        help='predict occupancy apart from color, and train with occupancy BCE and L1 color on occupied voxels')
    parser.add_argument('--smoke', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--evaluate', type=Path, metavar='WEIGHTS')
    mode.add_argument('--init-weights', type=Path, help='Fine-tune with fresh Adam and no warmup')
    mode.add_argument('--resume', type=Path, metavar='RUN')
    args = parser.parse_args()
    if not os.getenv('SLURM_JOB_ID') or socket.gethostname().split('.')[0] == 'grogu':
        parser.error('Use sbatch train.sbatch on GROGU')
    cfg = json.loads((HERE/'configs/rgbd_sd_v2_paper.json').read_text())
    cfg.update(batch_size=8, microbatch_size=4, keep_top=4000)
    cfg.update(presets[args.dataset])
    if args.eval_split == 'test':
        if not args.evaluate or args.dataset == 'aloha':
            parser.error('Test split requires --evaluate and a dataset with test frames')
        cfg.update(eval_split='test')
    if args.init_weights:
        cfg.update(init_weights=str(args.init_weights.resolve()), warmup_epoch=0)
    if args.steps_per_epoch is not None:
        if args.steps_per_epoch < 1:
            parser.error('Expected a positive step count')
        cfg.update(steps_per_epoch=args.steps_per_epoch)
    if args.surface_intensity_weight or args.empty_rgb_weight:
        cfg.update(surface_intensity_weight=args.surface_intensity_weight, empty_rgb_weight=args.empty_rgb_weight)
    if args.voxel_loss:
        if args.surface_intensity_weight or args.empty_rgb_weight:
            parser.error('--voxel-loss replaces the surface supervision weights')
        cfg.update(separate_occupancy=True, rgb_paper_components=['proposals', 'scale_prior'])
    cfg.update(dataset=args.dataset, backend=args.backend, clustering=args.clustering,
               root=str(ROOT/cfg['root']))
    for key in ('ds','tasks','run_prefix'):
        cfg.pop(key, None)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error('Expected a positive epoch count')
        cfg['num_epochs'] = args.epochs
    job = os.environ['SLURM_JOB_ID']
    name = f'{args.dataset}_{args.backend}_{args.clustering}_{job}'
    if args.surface_intensity_weight or args.empty_rgb_weight:
        name += f'_intensity{args.surface_intensity_weight:g}_empty{args.empty_rgb_weight:g}'
    if args.voxel_loss:
        name += '_voxel'
    folder = args.resume or ROOT/'runs'/name
    if args.smoke:
        if args.resume:
            parser.error('Smoke tests cannot resume a run')
        scratch = tempfile.TemporaryDirectory(prefix=name)
        folder = Path(scratch.name)
    if args.evaluate or args.init_weights:
        saved = (args.evaluate or args.init_weights).parent/'config.json'
        if saved.exists():
            original = json.loads(saved.read_text())
            if (original.get('backend', args.backend) != args.backend or
                    original.get('clustering', 'kmeans') != args.clustering):
                parser.error('Encoder or clustering differs from the saved configuration')
    if args.resume:
        if not (folder/'last.pt').is_file():
            parser.error('Expected a run directory containing last.pt')
        saved = json.loads((folder/'config.json').read_text())
        if 'init_weights' in saved:
            cfg.update(init_weights=saved['init_weights'], warmup_epoch=0)
    else:
        folder.mkdir(parents=True, exist_ok=args.smoke or bool(os.getenv('SLURM_RESTART_COUNT')))
        write_json(folder/'config.json', cfg)
    gpu = gpu_metadata()
    log(f'{folder} on {socket.gethostname()} {gpu}')
    write_json(folder/f'hardware_{job}.json', dict(gpu=gpu, host=socket.gethostname(), args=vars(args) | {
        'resume':str(args.resume), 'evaluate':str(args.evaluate), 'init_weights':str(args.init_weights)}))
    stop = threading.Event()
    monitor = threading.Thread(target=monitor_gpu, args=(gpu['uuid'],folder/f'gpu_{job}.csv',stop))
    monitor.start()
    try:
        run(cfg, folder, args.smoke, args.evaluate)
    finally:
        stop.set()
        monitor.join()
        if args.smoke:
            scratch.cleanup()


if __name__ == '__main__':
    main()
