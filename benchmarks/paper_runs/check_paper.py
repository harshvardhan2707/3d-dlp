"""The authors' January commit in our trainer: same loss with the original and the fast paste, time per update, memory, and scoring."""
import time

import torch

from long_run import Stack, adapt, build, config, grid, root

cfg = config('stack', 'paper')
print({k: cfg[k] for k in ('beta_kl', 'kl_balance', 'offset_std', 'anchor_s', 'n_kp_enc', 'lambda_color', 'lr')})
net, native = build(cfg, 0, root/'runs/paper_runs/check_paper', 'stack', 'paper')
prior = net.encoder_module.particle_enc.prior_encoder if hasattr(net.encoder_module.particle_enc, 'prior_encoder') else net.prior_module
print('proposals', type(prior).__name__, {k: getattr(prior, k, None) for k in ('prior_mode', 'append_xyz', 'keep_top', 'sample_m', 'iters')}, 'parameters', sum(p.numel() for p in net.parameters()))
ds = Stack()
x = grid([ds.get(i*500) for i in range(8)])
net.train()


def step():
    torch.manual_seed(7)
    net.zero_grad(set_to_none=True)
    p = net(x, warmup=False, with_loss=True, beta_kl=cfg['beta_kl'], beta_rec=cfg['beta_rec'], kl_balance=cfg['kl_balance'], recon_loss_type=cfg['recon_loss_type'],
            recon_loss_func=native.calc_reconstruction_loss, beta_obj=cfg['beta_obj'], lambda_color=cfg['lambda_color'])
    p['loss_dict']['loss'].backward()
    return p['loss_dict'], p['rec_rgb'].detach().clone(), torch.cat([q.grad.flatten() for q in net.parameters() if q.grad is not None])


def seconds():
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(4):
        step()
    torch.cuda.synchronize()
    return (time.time()-t)/4


net(x, warmup=True, with_loss=False)
a, again = step(), step()
slow = seconds()
adapt(net, 'original', 0)
b = step()
fast = seconds()
print({k: round(float(v), 3) for k, v in a[0].items()})
gap = lambda u, v: float((u-v).norm()/v.norm())
print('loss', float(a[0]['loss']), float(b[0]['loss']), 'max color gap', float((a[1]-b[1]).abs().max()), 'gradient gap', gap(b[2], a[2]), 'repeat', gap(again[2], a[2]))
print(torch.cuda.get_device_name(), 'seconds for 8 scenes: original paste', slow, 'fast paste', fast, 'peak GiB', torch.cuda.max_memory_allocated()/2**30)
assert (a[1]-b[1]).abs().max() < 1e-3 and gap(b[2], a[2]) < max(5e-3, 3*gap(again[2], a[2]))
print('PASS')
