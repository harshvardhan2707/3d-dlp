"""Separable paste against grid_sample: values, gradients, one full training loss, and paste-only time."""
import sys
import time

import torch

from fast import separable_paste
from shared import load, presence, root

arm = sys.argv[1]
run = presence(arm, 'always', 'aloha')
m = run.m
net, _ = load(run, root/f'runs/aloha_presence4k/{arm}/always/last.pt')
module = sys.modules[type(net.decoder_module).__module__]
stock = module.spatial_transform
ds = run.dataset()
x, mask, meta = ds.batch([0, 1000, 2000, 3000], 'cuda')


def step():
    torch.manual_seed(7)
    net.zero_grad(set_to_none=True)
    p = net(x, meta=meta, gt_occ_mask=mask, with_loss=True, beta_kl=m.cfg['beta_kl'], kl_balance=m.cfg['kl_balance'], beta_rec=1., beta_obj=0.)
    p['loss_dict']['loss'].backward()
    return p['loss_dict']['loss'].detach(), p['rec_rgb'].detach().clone(), torch.cat([q.grad.flatten() for q in net.parameters() if q.grad is not None])


net.train()
a, again = step(), step()
separable_paste(net)
b = step()
fast = module.spatial_transform
relative = lambda u, v: float((u-v).norm()/v.norm())
print(arm, 'loss', float(a[0]), float(b[0]), 'max RGB gap', float((a[1]-b[1]).abs().max()), 'gradient gap', relative(b[2], a[2]), 'stock repeat', relative(again[2], a[2]))
assert (a[1]-b[1]).abs().max() < 1e-4 and relative(b[2], a[2]) < max(1e-3, 3*relative(again[2], a[2]))
torch.manual_seed(0)
image = torch.randn(96, 4, 8, 8, 8, device='cuda')
where, scale = torch.rand(96, 3, device='cuda')*2-1, torch.rand(96, 3, device='cuda')*.4+.02
probe = torch.randn(96, 4, 64, 64, 64, device='cuda')
results = {}
for key, call in (('stock', stock), ('separable', fast)):
    args = [t.clone().requires_grad_() for t in (image, where, scale)]
    times = []
    for i in range(12):
        torch.cuda.synchronize()
        t = time.perf_counter()
        y = call(*args, (96, 4, 64, 64, 64), inverse=True, padding_mode='border')
        g = torch.autograd.grad(y, args, probe)
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-t))
    results[key] = (y.detach(), g)
    print(key, 'paste forward+backward ms', sorted(times[3:])[4])
y, g = results['stock']
z, q = results['separable']
print('random patches: max value gap', float((y-z).abs().max()), 'gradient gaps patch/center/scale', [relative(u, v) for u, v in zip(q, g)])
assert (y-z).abs().max() < 2e-3 and all(relative(u, v) < 5e-3 for u, v in zip(q, g))
print('PASS', arm)
