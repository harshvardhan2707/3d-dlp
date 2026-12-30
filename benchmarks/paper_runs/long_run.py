"""Longer matched trainings on data the 3D-DLP paper uses.

usage: long_run.py NAME --data stack|shapes --method original|ours --seed N [--margin M --lift W] [--updates N]

original  the released model, loss and blending (frozen source of release c1e90ab)
          with --code paper: the authors' commit a8eabc3 (Jan 26, 2026) and its Stack config. Its proposals match the paper (Lab and position,
          4,000 kept, 2,048 sampled, 5 iterations) and its reconstruction loss is not yet divided by 64, unlike the release
ours      separate occupancy with the voxel loss, background kept at table height, opacity ending at the box edge, the paper's blending rule
Both use the same network, starting weights per seed, frame order, optimizer, microbatches and paste speed-up (same output).
Exit code 75 asks the job script to queue the rest of the run again.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

a = argparse.ArgumentParser()
a.add_argument('name')
a.add_argument('--data', choices=('stack', 'shapes'), required=True)
a.add_argument('--method', choices=('original', 'ours'), required=True)
a.add_argument('--seed', type=int, default=0)
a.add_argument('--margin', type=int, default=0, help='voxels above the table that the background may still draw')
a.add_argument('--level', type=int, default=0, help='occupied voxels more than this above the table count as objects in the loss')
a.add_argument('--lift', type=float, default=1.)
a.add_argument('--updates', type=int, default=0, help='0 = the full budget')
a.add_argument('--micro', type=int, default=8)
a.add_argument('--code', choices=('release', 'paper'), default='release', help='which commit of the authors the original comes from')
a.add_argument('--beta-kl', type=float, help='replaces the KL weight of the config; recorded in the saved config')

root = Path(__file__).resolve().parents[2]
SOURCE = root/'runs/gs_ref/source/dense'
PAPER = root/'runs/gs_ref/source/paper_a8eabc3'
OURS = root/'benchmarks/particle_opacity'
BUDGET = dict(stack=(32, 50), shapes=(16, 20))  # Batch size, epochs.


def config(data, code='release'):
    if code == 'paper':  # The authors' own Stack file, deleted before the release. Batch size and epochs follow the paper (BUDGET).
        assert data == 'stack'
        return json.loads((PAPER/'configs/experiments/rgb/mimicgen_rgb_stack.json').read_text())
    cfg = json.loads((root/'data/gs_ref/repro_gs.json').read_text())
    if data == 'stack':  # The authors' MimicGen RGB-voxel settings, 24 particles.
        theirs = json.loads((root/'3d-dlp/configs/mimicgen_rgb.json').read_text())
        cfg.update({k: theirs[k] for k in ('beta_kl', 'beta_obj', 'kl_balance', 'offset_std', 'anchor_s')})
    return cfg


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def build(cfg, seed, out, data, code='release'):
    """The authors' own model construction, taken from their trainer."""
    source, made = PAPER if code == 'paper' else SOURCE, []
    for p in (str(OURS), str(root/'benchmarks/aloha_box'), str(source)):
        sys.path.insert(0, p)
    sys.path.append(str(root.parent/'oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages'))  # Only for the plotting packages the trainer imports.
    os.chdir(source)
    import train_dlp_voxel as native
    assert Path(native.__file__).resolve().parent == source
    model = native.DLP

    def keep(*a, **k):  # The January trainer does not return its model.
        made.append(model(*a, **k))
        return made[-1]
    seed_all(42+seed)
    with patch.object(native, 'get_config', return_value=dict(cfg, num_epochs=0)), patch.object(native, 'get_point_cloud_dataset', return_value=[0]), \
            patch.object(native, 'prepare_logdir', return_value=str(out)), patch.object(native, 'save_code_backup', return_value=''), \
            patch.object(native, 'save_config'), patch.object(native, 'log_line'), patch.object(native, 'wandb'), patch.object(native, 'DLP', keep):
        native.train_dlp_pc()
    net = made[0].cuda()
    if data == 'shapes' and seed == 0:  # The starting weights of the finished 40,000-update run.
        net.load_state_dict(torch.load(root/'runs/gs_ref/initial.pt', weights_only=True, map_location='cpu'), strict=True)
    return net, native


def adapt(net, method, margin):
    from fast import separable_paste
    from losses import hide_above_table, split_occupancy
    separable_paste(net)
    if method == 'original':
        return {}
    now = split_occupancy(net, bounded=True, honest=True)
    hide_above_table(net, now, margin)
    return now


def grid(rows):
    x = torch.zeros(len(rows), 3, 64**3, device='cuda')
    for j, (v, c) in enumerate(rows):
        x[j, :, torch.as_tensor(v, device='cuda').long()] = torch.as_tensor(c, device='cuda').float().T
    return x.view(-1, 3, 64, 64, 64)


class Shapes:
    def __init__(self):
        self.parts = [torch.load(root/f'data/gs_ref/packed/{s:02}.pt', weights_only=True) for s in range(26)]

    def __len__(self):
        return 32000

    def get(self, i):
        s, r = divmod(i, 1250)
        p = self.parts[s]
        lo, hi = p['offsets'][r:r+2]
        c = p['coords'][lo:hi].long()
        return c[:, 0]*4096+c[:, 1]*64+c[:, 2], p['values'][lo:hi]


class Stack:
    def __init__(self):
        self.rows = torch.load(root/'data/paper_runs/stack_train.pt', weights_only=False)  # Written by prep.py.

    def __len__(self):
        return len(self.rows)

    def get(self, i):
        return self.rows[i]['v'], self.rows[i]['color'].astype(np.float32)


def save(obj, path):
    torch.save(obj, path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)


def main(a):
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count() == 1
    out = root/'runs/paper_runs'/a.data/a.name
    out.mkdir(parents=True, exist_ok=True)
    kl, code = vars(a).pop('beta_kl'), vars(a).pop('code')  # Kept out of the run settings, so that runs started before these options can still resume.
    assert code == 'release' or a.method == 'original'
    cfg = config(a.data, code)
    if kl is not None:
        cfg['beta_kl'] = kl
    batch, epochs = BUDGET[a.data]
    ds = Shapes() if a.data == 'shapes' else Stack()
    per_epoch = len(ds)//batch
    total = a.updates or per_epoch*epochs
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
    net, native = build(cfg, a.seed, out, a.data, code)
    now = adapt(net, a.method, a.margin)
    from losses import table_loss, voxel_loss
    from shared import source_record
    from train_all import restore_projection
    settings = dict(vars(a), batch=batch, total=total, frames=len(ds), config=cfg, parameters=sum(p.numel() for p in net.parameters()), source=source_record(net))
    if code != 'release':
        settings['code'] = code
    known = out/'settings.json'
    if known.exists():
        old = json.loads(known.read_text())
        assert {k: old[k] for k in settings} == json.loads(json.dumps(settings)), 'This folder holds another run'
    net.train()
    with torch.no_grad():
        net(grid([ds.get(0), ds.get(1)]), warmup=True, with_loss=False)  # Creates the late (unused) decoder layer before Adam.
    last, step, seconds, history = out/'last.pt', 0, 0., []
    ck = torch.load(last, weights_only=True, map_location='cpu') if last.exists() else None
    if ck:
        restore_projection(net, ck['model'], 'cuda')
        net.load_state_dict(ck['model'], strict=True)
    opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'], betas=cfg['adam_betas'], eps=cfg['adam_eps'], weight_decay=cfg['weight_decay'])
    if ck:
        opt.load_state_dict(ck['optimizer'])
        step, seconds, history = ck['step'], ck['seconds'], ck['history']
        print('resuming from', step, flush=True)
    known.write_text(json.dumps(dict(settings, gpu=torch.cuda.get_device_name(), job=os.environ['SLURM_JOB_ID']), indent=1))
    print(a, 'frames', len(ds), 'updates', total, torch.cuda.get_device_name(), 'parameters', settings['parameters'], flush=True)
    deadline = int(os.environ.get('SLURM_JOB_END_TIME', time.time()+3600))-240

    def loss_of(x, warmup):
        solid = x.abs().sum(1) > 0
        p = net(x, warmup=warmup, with_loss=True, beta_kl=cfg['beta_kl'], beta_rec=cfg['beta_rec'], kl_balance=cfg['kl_balance'],
                recon_loss_type=cfg['recon_loss_type'], recon_loss_func=native.calc_reconstruction_loss, beta_obj=cfg['beta_obj'],
                **(dict(lambda_color=cfg['lambda_color']) if code == 'paper' else dict(gt_occ_mask=solid)))
        parts = p['loss_dict']
        if a.method == 'original':
            return parts['loss'], p
        fit = voxel_loss(now['occ'], p['rec_rgb'].float(), x, solid[:, None].float(), a.lift, a.level)+table_loss(now, x, a.margin)
        return fit/len(x)/64+cfg['beta_kl']*parts['kl']+cfg['beta_obj']*parts['loss_obj_reg']+1e-3*parts['alpha_sparsity'], p

    def keep():
        save(dict(model=net.state_dict(), optimizer=opt.state_dict(), step=step, seconds=seconds, history=history), last)

    begin, mark = step, time.time()
    while step < total:
        epoch, j = divmod(step, per_epoch)
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(1000*(a.seed+1)+epoch)).tolist()
        ids = order[j*batch:(j+1)*batch]
        torch.manual_seed(420000+step+1000000*a.seed)
        opt.zero_grad(set_to_none=True)
        value, active = 0., 0.
        for k in range(0, batch, a.micro):
            x = grid([ds.get(i) for i in ids[k:k+a.micro]])
            loss, p = loss_of(x, epoch < cfg['warmup_epoch'])
            (loss*len(x)/batch).backward()
            value = value+loss.detach()*len(x)/batch
            active = active+(p['obj_on'].detach() > .5).float().sum()/batch
            del p, loss
        opt.step()
        step += 1
        if step % 50 == 0 or step == total or step-begin == 20:
            value = float(value)
            assert np.isfinite(value), step
            seconds, mark = seconds+time.time()-mark, time.time()
            if step % 500 == 0 or a.updates or step-begin <= 50:
                history.append(dict(step=step, loss=value, active=float(active), seconds=seconds))
                print(history[-1], f'peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB', flush=True)
        if step % 500 == 0 or step == total:
            keep()
        if step % (total//4) == 0 and not a.updates:
            save(dict(model=net.state_dict(), step=step), out/f'step_{step}.pt')
        if step < total and time.time() > deadline:
            seconds += time.time()-mark
            keep()
            sys.exit(75)
    save(dict(model=net.state_dict(), step=step), out/'final.pt')
    print('TRAINED', a.name, step, 'updates in', round(seconds/3600, 2), 'h', flush=True)


if __name__ == '__main__':
    main(a.parse_args())
