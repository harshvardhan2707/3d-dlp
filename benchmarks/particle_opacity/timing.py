"""Component times for one training update and batch-one inference, dense and sparse on one GPU.

usage: timing.py ARM train|infer MODE
Every task also times tf32 (or fp32 where TF32 does not exist) so modes can be compared across nodes.
"""
import json
import os
import statistics
import sys
from collections import defaultdict

import numpy as np
import torch

from shared import load, presence, root, source_record

arm, work, mode = sys.argv[1:4]
# Optional fourth argument: comma-separated replacements from fast.py, e.g. paste,fastinit-10
extras = sys.argv[4].split(',') if len(sys.argv) > 4 else []
run = presence(arm, 'always', 'aloha')
m = run.m
MODES = dict(fp32=(False, None, True, False), tf32=(True, None, True, False), tf32_fast=(True, None, False, True),
             bf16=(True, torch.bfloat16, True, False), bf16_fast=(True, torch.bfloat16, False, True),
             fp16=(False, torch.float16, True, False), fp32_fast=(False, None, False, True))
turing = any(k in torch.cuda.get_device_name() for k in ('RTX 2080', 'Quadro RTX 6000'))
reference = 'fp32' if turing else 'tf32'
WARM, TIMED = 10, 30

net, step = load(run, root/f'runs/aloha_presence4k/{arm}/always/last.pt')
if extras:
    from fast import kmeans, separable_paste
    for item in extras:
        separable_paste(net) if item == 'paste' else kmeans(net, item)
dec = net.decoder_module
spans, marks, grads = [], [], []


def stamp():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def wrap(owner, attr, key, outputs=None):
    call = getattr(owner, attr)

    def timed(*a, **k):
        s = stamp()
        y = call(*a, **k)
        spans.append((key, s, stamp()))
        if outputs and torch.is_grad_enabled():
            for t in outputs(y, a, k):
                if t is not None and t.requires_grad:
                    t.register_hook(lambda g, key=key: grads.append((key, stamp())) and None)
        return y
    setattr(owner, attr, timed)


wrap(net.prior_module, 'encode_prior', 'proposals')
wrap(net, 'encode_all', 'encode_total')
for mod in net.encoder_module.modules():
    if type(mod).__name__ == 'Encoder':
        wrap(mod, 'forward', 'encoder_cnn')
# A block's backward begins when gradients reach its output and ends when the next block's begins.
wrap(dec.particle_dec, 'forward', 'fg_decoder', lambda y, a, k: [y])
wrap(dec, 'translate_patches', 'paste', lambda y, a, k: [y])
wrap(dec, 'composite_rgb', 'composite', lambda y, a, k: [y[1], y[2]])
wrap(dec.bg_dec, 'forward', 'bg_decoder', lambda y, a, k: [y])
wrap(net, 'decode_all', 'decode_total', lambda y, a, k: [])
elbo = net.calc_elbo


def float_elbo(x, output, **k):
    with torch.autocast('cuda', enabled=False):
        return elbo(x, {n: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for n, v in output.items()}, **k)


net.calc_elbo = float_elbo
wrap(net, 'calc_elbo', 'loss')
decode_all = net.decode_all


def decoder_inputs(*a, **k):
    if torch.is_grad_enabled():
        for t in a[:3]:
            if t.requires_grad:
                t.register_hook(lambda g: grads.append(('encoder', stamp())) and None)
    return decode_all(*a, **k)


net.decode_all = decoder_inputs
ds = run.dataset()
opt = torch.optim.Adam(net.parameters(), lr=0.)
ids = [0, 1000, 2000, 3000, 1, 1001, 2001, 3001]
batches = [ds.batch(ids[j:j+4], 'cuda') for j in (0, 4)]
singles = [ds.batch([i], 'cuda') for i in ids]


def update(dtype):
    pieces = defaultdict(float)
    todo = []
    begin = stamp()
    opt.zero_grad(set_to_none=True)
    for x, mask, meta in batches:
        a = stamp()
        with torch.autocast('cuda', dtype=dtype or torch.float16, enabled=dtype is not None):
            p = net(x, meta=meta, gt_occ_mask=mask, with_loss=True, beta_kl=m.cfg['beta_kl'], kl_balance=m.cfg['kl_balance'], beta_rec=1., beta_obj=0.)
        loss = p['loss_dict']['loss']/2
        del p
        b = stamp()
        grads.clear()
        loss.backward()
        c = stamp()
        # Keep the first arrival per block, in arrival order.
        seen, order = set(), []
        for key, e in grads:
            if key not in seen:
                seen.add(key)
                order.append((key, e))
        todo += [('forward', a, b), ('back_loss', b, order[0][1] if order else c)]
        todo += [('back_'+key, e, order[i+1][1] if i+1 < len(order) else c) for i, (key, e) in enumerate(order)]
    d = stamp()
    opt.step()
    end = stamp()
    end.synchronize()
    for key, s, e in todo+spans+[('adam', d, end), ('total', begin, end)]:
        pieces[key] += s.elapsed_time(e)
    spans.clear()
    return pieces


@torch.inference_mode()
def infer(dtype, i):
    x = singles[i % len(singles)][0]
    torch.cuda.synchronize()
    begin = stamp()
    with torch.autocast('cuda', dtype=dtype or torch.float16, enabled=dtype is not None):
        net(x, deterministic=True)
    end = stamp()
    end.synchronize()
    pieces = defaultdict(float)
    for key, s, e in spans+[('total', begin, end)]:
        pieces[key] += s.elapsed_time(e)
    spans.clear()
    return pieces


@torch.inference_mode()
def outputs(dtype):
    """Observed-surface RGB on fixed proposals, to measure the change from FP32."""
    result = []
    for x, mask, meta in singles:
        with torch.autocast('cuda', dtype=dtype or torch.float16, enabled=dtype is not None):
            p = net(x, meta=meta, deterministic=True)
        rec = p['rec_rgb'].float().reshape(3, -1)[:, mask.reshape(-1)]
        result.append((rec, x.reshape(3, -1)[:, mask.reshape(-1)]))
    spans.clear()
    return result


def configure(key):
    tf, dtype, det, bench = MODES[key]
    torch.backends.cudnn.allow_tf32 = tf
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = det, bench
    return dtype


net.eval()
base = outputs(configure('fp32'))
report = {}
for key in dict.fromkeys((reference, mode)):
    dtype = configure(key)
    net.eval()
    now = outputs(dtype)
    n = sum(t.numel() for _, t in now)
    change = sum(float((a-b).abs().sum()) for (a, _), (b, _) in zip(now, base))/n
    mse = sum(float((a-t).square().sum()) for a, t in now)/n
    if work == 'train':
        net.train()
    samples = []
    for i in range(WARM+TIMED):
        if i == WARM:
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(42+i)
        samples.append(update(dtype) if work == 'train' else infer(dtype, i))
    kept = samples[WARM:]
    report[key] = dict(ms={k: round(statistics.median(s[k] for s in kept), 2) for k in kept[0]},
                       p10_p90=[round(float(np.percentile([s['total'] for s in kept], q)), 2) for q in (10, 90)],
                       peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3), rgb_change_from_fp32=change, occupied_mse=mse)
    print(arm, work, key, json.dumps(report[key]), flush=True)
folder = root/'runs/particle_opacity4k/timing'
folder.mkdir(parents=True, exist_ok=True)
gpu = torch.cuda.get_device_name()
km = net.prior_module.rgb_km
print('k-means K, kept, sampled, iters', km.K, km.keep_top, km.sample_m, km.iters)
m.write_json(folder/f"{work}_{gpu.split()[-1]}_{'+'.join([mode]+extras)}_{arm}.json", dict(arm=arm, work=work, replacements=extras, gpu=gpu, node=os.uname().nodename, job=m.job, step=step,
             batch='8 as 2x4' if work == 'train' else 1, warmup=WARM, timed=TIMED, source=source_record(net), results=report))
