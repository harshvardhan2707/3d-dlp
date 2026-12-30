"""ALOHA 4k trainer with one switch per tested change. With no switches it repeats the
always-on loop in benchmarks/rlbench_presence/train.py.

usage: fit.py NAME [--gate always|learned] [--bounded] [--seed-offset N] [--intensity W --empty W] [--resume]
              [--arm dense|sparse] [--fast]
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from shared import bound_opacity, presence, root, source_record


def extra_rgb_loss(p, x, mask, intensity, empty):
    """Surface-intensity and empty-space terms from 3d-dlp, on the frozen loss's /64 scale."""
    rec = p['rec_rgb'].reshape(x.shape)
    occ = mask[:, None].float()
    surface = 3*(rec.mean(1, keepdim=True)-x.mean(1, keepdim=True)).square()*occ
    return (intensity*surface.sum()+empty*(rec.abs()*(1-occ)).sum())/len(x)/x.shape[2]


def fit(run, out, gate, bounded=False, seed_offset=0, intensity=0., empty=0., resume=False, stop=6000, fast=False):
    m = run.m
    if fast:  # Exact separable paste, and cuDNN free to pick its fastest algorithms.
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
    out.mkdir(parents=True, exist_ok=resume)
    settings = dict(gate=gate, bounded=bounded, seed_offset=seed_offset, intensity=intensity, empty=empty, arm=m.arm, fast=fast)
    m.write_json(out/'settings.json', settings)
    m.out = out
    ds = run.dataset()
    net = m.build('cuda')
    net.load_state_dict(torch.load(run.base/'initial.pt', weights_only=True, map_location='cpu'), strict=True)
    if gate == 'always':
        run.disable_presence(net)
    if fast:
        from fast import separable_paste
        separable_paste(net)
    if bounded:
        bound_opacity(net)
    m.seed()
    x, mask, meta = ds.batch([0, 1], 'cuda')
    with torch.no_grad():
        net.eval()  # Also materializes the lazy decoder projection before Adam is built.
        p = net(x, meta=meta, with_loss=True, deterministic=True, gt_occ_mask=mask, beta_obj=m.cfg['beta_obj'])
        torch.testing.assert_close(p['dec_objects']+p['bg_mask']*p['bg_rgb'], p['rec_rgb'])
    del p, x, mask, meta
    prior = hashlib.sha256(ds.prior['kmeans_kp'].numpy().tobytes()+ds.prior['kmeans_cov'].numpy().tobytes()).hexdigest()
    reference = json.loads((root/'runs/aloha_presence4k/dense/always/manifest.json').read_text())
    assert prior == reference['prior_sha256'] and [list(k) for k in ds.keys] == reference['frames']
    m.write_json(out/'manifest.json', dict(settings, frames=ds.keys, prior_sha256=prior, source=source_record(net), job=m.job,
                 gpu=torch.cuda.get_device_name(), tf32=torch.backends.cudnn.allow_tf32, beta_obj=m.cfg['beta_obj']))
    opt = torch.optim.Adam(net.parameters(), lr=m.cfg['lr'], betas=m.cfg['adam_betas'], eps=m.cfg['adam_eps'], weight_decay=m.cfg['weight_decay'])
    start = 0
    if resume and (out/'last.pt').exists():
        saved = torch.load(out/'last.pt', weights_only=True, map_location='cpu')
        net.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        start = saved['epoch']
        del saved
    history = []
    for epoch in range(start, 12):
        net.train()
        order = torch.randperm(4000, generator=torch.Generator().manual_seed(43+epoch)).tolist()
        for j in range(0, 4000, 8):
            step = epoch*500+j//8+1
            torch.manual_seed(420000+step+seed_offset)
            opt.zero_grad(set_to_none=True)
            for k in (0, 4):
                x, mask, meta = ds.batch(order[j+k:j+k+4], 'cuda')
                p = net(x, meta=meta, gt_occ_mask=mask, warmup=epoch == 0, with_loss=True,
                        beta_kl=m.cfg['beta_kl'], kl_balance=m.cfg['kl_balance'], beta_rec=1., beta_obj=m.cfg['beta_obj'])
                value = p['loss_dict']['loss']
                if intensity or empty:
                    value = value+extra_rgb_loss(p, x, mask, intensity, empty)
                gates = p['obj_on'].detach().reshape(4, 24)
                assert torch.isfinite(value)
                (value/2).backward()
                del p
            opt.step()
            if step == 1 or step % 25 == 0:
                status = dict(step=step, total=6000, epoch=epoch+1, active=float((gates > .5).float().sum(-1).mean()),
                              loss_last_microbatch=float(value.detach()), utc=m.utc(), job=m.job)
                history.append(status['loss_last_microbatch'])
                m.write_json(out/'status.json', status)
                print(status, flush=True)
            if step == stop:
                if stop == 6000:
                    m.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), epoch=12), out/'last.pt')
                return net, history
        m.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), epoch=epoch+1), out/'last.pt')
    return net, history


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('--gate', choices=('always', 'learned'), default='always')
    a.add_argument('--bounded', action='store_true')
    a.add_argument('--seed-offset', type=int, default=0)
    a.add_argument('--intensity', type=float, default=0.)
    a.add_argument('--empty', type=float, default=0.)
    a.add_argument('--resume', action='store_true')
    a.add_argument('--arm', choices=('dense', 'sparse'), default='dense')
    a.add_argument('--fast', action='store_true')
    a = a.parse_args()
    fit(presence(a.arm, a.gate, 'aloha'), root/'runs/particle_opacity4k'/a.name, a.gate, a.bounded,
        a.seed_offset, a.intensity, a.empty, a.resume, fast=a.fast)
