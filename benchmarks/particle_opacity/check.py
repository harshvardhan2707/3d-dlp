"""Checks before training: trainer equivalence over 25 updates, and the bounded-opacity patch."""
import sys

import torch

from fit import fit
from shared import bound_opacity, load, presence, root

which = sys.argv[1]
arm = sys.argv[2] if len(sys.argv) > 2 else 'dense'
fast = 'fast' in sys.argv[3:]
run = presence(arm, 'always', 'aloha')
m = run.m
scratch = root/'runs/particle_opacity4k/checks'/m.job
torch.set_printoptions(precision=6)


class Done(Exception):
    pass


def original(tag):
    """Run the unmodified trainer, stopping when it reports update 25."""
    out = scratch/tag
    out.mkdir(parents=True)
    run.out = m.out = out
    built, losses = [], []
    build, write = m.build, m.write_json

    def keep(device):
        built.append(build(device))
        return built[-1]

    def watch(path, data):
        write(path, data)
        if 'loss_last_microbatch' in data:
            losses.append(data['loss_last_microbatch'])
            if data['step'] == 25:
                raise Done
    m.build, m.write_json = keep, watch
    try:
        run.run()
    except Done:
        pass
    finally:
        m.build, m.write_json = build, write
    return built[0], losses


def gap(a, b):
    a, b = [torch.cat([p.detach().flatten() for p in n.parameters()]) for n in (a, b)]
    return float((a-b).norm()/b.norm()), float((a-b).abs().max())


if which == 'trainer':
    first, l1 = original('original_a')
    second, l2 = original('original_b')
    new, l3 = fit(run, scratch/'new', 'always', stop=25, fast=fast)
    noise, change = gap(second, first), gap(new, first)
    print('losses at updates 1 and 25', l1, l2, l3)
    print('relative and max parameter gap: original repeat', noise, ' new trainer', change)
    assert l3[0] == l1[0] or abs(l3[0]-l1[0]) <= 1e-5*abs(l1[0])
    assert change[0] <= max(3*noise[0], 1e-6), 'New trainer differs from the original by more than its own repeat'
else:
    net, _ = load(run, run.root/'runs/aloha_presence4k'/arm/'always/last.pt')
    if fast:
        from fast import separable_paste
        separable_paste(net)
    ds = run.dataset()
    x, mask, meta = ds.batch([0, 1000, 2000, 3000], 'cuda')
    grid = (torch.arange(64, device='cuda')+.5)/32-1
    zz, yy, xx = torch.meshgrid(grid, grid, grid, indexing='ij')
    with torch.no_grad():
        before = net(x, meta=meta, deterministic=True)
        bound_opacity(net)
        after = net(x, meta=meta, deterministic=True)
    z, half = after['z'].reshape(4, 24, 3), after['z_scale'].sigmoid().reshape(4, 24, 3)
    reach = ((torch.stack((xx, yy, zz)).reshape(1, 1, 3, -1)-z[..., None]).abs()/half[..., None]).amax(2)
    a, b = [q['alpha_masks'].reshape(4, 24, -1) for q in (before, after)]
    ps = net.decoder_module.particle_dec(after['z_features'].reshape(96, -1)).shape[-1]
    core, outside = reach <= 1-1/ps, reach >= 1+1/ps
    print('patch size', ps, 'core voxels', int(core.sum()), 'opacity outside own box',
          float((a*(reach > 1)).sum()/a.sum()), '->', float((b*(reach > 1)).sum()/b.sum()))
    assert core.any() and (a[core]-b[core]).abs().max() < 1e-5 and b[outside].abs().max() < 1e-6
    torch.testing.assert_close(after['dec_objects']+after['bg_mask']*after['bg_rgb'], after['rec_rgb'])
    net.train()
    kept = []
    decode = net.decoder_module.decode_rgb_unified

    def record(z_kp, feats, z_scale=None, **k):
        z_kp.retain_grad(), z_scale.retain_grad()
        kept.extend((z_kp, z_scale))
        return decode(z_kp, feats, z_scale=z_scale, **k)
    net.decoder_module.decode_rgb_unified = record
    p = net(x, meta=meta, gt_occ_mask=mask, with_loss=True, beta_kl=m.cfg['beta_kl'], kl_balance=m.cfg['kl_balance'], beta_rec=1., beta_obj=0.)
    p['loss_dict']['loss'].backward()
    for label, t in zip(('center', 'scale'), kept):
        assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0
        print(label, 'gradient norm', float(t.grad.norm()))
    assert all(torch.isfinite(q.grad).all() for q in net.parameters() if q.grad is not None)
print('PASS', which, flush=True)
