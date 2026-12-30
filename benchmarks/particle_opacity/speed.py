"""Whole training update and batch-one latency for combinations of exact and precision speedups, on one GPU.

usage: speed.py train|infer
"""
import json
import statistics
import sys

import torch

from shared import load, presence, root

work = sys.argv[1]
run = presence('dense', 'always', 'aloha')
m = run.m
from fast import kmeans, separable_paste

# name: paste, bf16, microbatch, channels_last, compile
MODES = dict(current=(0, 0, 4, 0, 0), paste=(1, 0, 4, 0, 0), paste_b8=(1, 0, 8, 0, 0), paste_bf16=(1, 1, 4, 0, 0), paste_bf16_b8=(1, 1, 8, 0, 0),
             paste_bf16_b8_last=(1, 1, 8, 1, 0), paste_bf16_b8_compile=(1, 1, 8, 0, 1), paste_b8_compile=(1, 0, 8, 0, 1))
ds = run.dataset()
ids = [0, 1000, 2000, 3000, 1, 1001, 2001, 3001]
stock = None
for name, (paste, bf16, micro, last, comp) in MODES.items():
    if work == 'infer' and micro == 4 and name != 'current':
        continue
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = name == 'current', name != 'current'
    net, _ = load(run, root/'runs/aloha_presence4k/dense/always/last.pt')
    module = sys.modules[type(net.decoder_module).__module__]
    stock = stock or module.spatial_transform
    module.spatial_transform = stock
    if paste:
        separable_paste(net)
        kmeans(net, 'fastinit-10')
    cnns = [net.decoder_module.bg_dec.cnn, net.decoder_module.particle_dec.cnn]+[q for q in net.encoder_module.modules() if type(q).__name__ == 'Encoder']
    for q in cnns:
        if last:
            q.to(memory_format=torch.channels_last_3d)
        if comp:
            q.compile()
    elbo = net.calc_elbo

    def full(x, output, **k):
        with torch.autocast('cuda', enabled=False):
            return elbo(x, {n: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for n, v in output.items()}, **k)
    net.calc_elbo = full
    try:
        times, losses = [], []
        if work == 'train':
            net.train()
            opt = torch.optim.Adam(net.parameters(), lr=0.)
            batches = [ds.batch(ids[j:j+micro], 'cuda') for j in range(0, 8, micro)]
        else:
            singles = [ds.batch([i], 'cuda')[0] for i in ids]
        for i in range(35):
            if i == 15:
                torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(42+i)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            begin.record()
            if work == 'train':
                opt.zero_grad(set_to_none=True)
                for x, mask, meta in batches:
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(bf16)):
                        p = net(x, meta=meta, gt_occ_mask=mask, with_loss=True, beta_kl=m.cfg['beta_kl'], kl_balance=m.cfg['kl_balance'], beta_rec=1., beta_obj=0.)
                    loss = p['loss_dict']['loss']/len(batches)
                    del p
                    loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            else:
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(bf16)):
                    net(singles[i % 8], deterministic=True)
            end.record()
            end.synchronize()
            times.append(begin.elapsed_time(end))
        row = dict(ms=round(statistics.median(times[15:]), 1), low=round(min(times[15:]), 1), high=round(max(times[15:]), 1),
                   peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2), last_loss=losses[-1] if losses else None)
    except Exception as e:
        row = dict(error=repr(e)[:300])
    print(work, name, json.dumps(row), torch.cuda.get_device_name(), flush=True)
    del net
    torch.cuda.empty_cache()
