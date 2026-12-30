"""One-step (0.1 s) errors of saved dynamics checkpoints, on training and held-out episodes.

usage: diagnose.py NAME=DYNAMICS.pth ...
True history in, next latent out. Errors are split into the box's own cells, the cells just outside it, and the rest.
Actions are the recorded ones, the last one held, or those of another clip.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'3d-world-simulator'))
from datasets.latent_seq import LatentSeqDataset
from models.dynamics_coarse3d import CoarseDynamics3D

H, N, B = 8, 160, 8
data = {}
for split in ('train', 'val'):
    ds = LatentSeqDataset(root/'runs/world_sim/latents'/split, H+1)
    pick = np.random.default_rng(0).choice(len(ds), N, replace=False)
    got = [r for r in torch.utils.data.DataLoader(torch.utils.data.Subset(ds, pick.tolist()), batch_size=B, num_workers=5)]
    data[split] = {k: torch.cat([g[k] for g in got]) for k in ('z_seq', 'actions', 'obj_occ')}
    print(split, len(ds.files), 'episodes', {k: tuple(v.shape) for k, v in data[split].items()}, flush=True)


@torch.inference_mode()
def score(net, mean, std, d):
    sums = {}
    def add(k, e, m):
        s = sums.setdefault(k, [0., 0.])
        s[0] += float((e*m).sum()); s[1] += float(m.sum())
    for i in range(0, N, B):
        z, o = d['z_seq'][i:i+B].cuda(), d['obj_occ'][i:i+B].cuda().float()
        act = ((d['actions'][i:i+B]-mean)/std).cuda()
        true, last = z[:, -1], z[:, -2]
        box = (o[:, -1].reshape(len(z), 1, *z.shape[-3:]) > 0).float()
        shell = F.max_pool3d(box, 5, 1, 2)-box
        moving = (((true-last)**2).mean(1, keepdim=True) > .02).float()
        masks = dict(box=box, shell=shell, rest=1-box-shell, moving=moving, weighted=1+19*o[:, -1].reshape(box.shape))
        held, other = act.clone(), act.roll(1, 0)
        held[:, -1] = held[:, -2]
        noise = torch.tensor([[.1]*H+[1.]], device='cuda').expand(len(z), -1)
        torch.manual_seed(i)
        x = torch.cat([z[:, :H], torch.randn_like(true)[:, None]], 1)
        preds = dict(still=last)
        for k, a in (('model', act), ('held', held), ('other', other)):
            with torch.autocast('cuda', dtype=torch.float16):
                preds[k] = net(x, a.permute(1, 0, 2), noise_std=noise, future_only=True)[:, -1].float()
        for k, q in preds.items():
            for m, w in masks.items():
                add(f'{k}/{m}', ((q-true)**2).mean(1, keepdim=True), w)
        # How far the prediction moves when the actions change, against how far the scene really moves.
        for k in ('held', 'other'):
            add(f'response/{k}', ((preds[k]-preds['model'])**2).mean(1, keepdim=True), moving)
    return {k: a/max(b, 1) for k, (a, b) in sums.items()}


out = {}
for arg in sys.argv[1:]:
    name, path = arg.split('=')
    ck = torch.load(root/path, map_location='cpu', weights_only=False)  # Our own files, or the re-saved released model.
    state = {k.removeprefix('_orig_mod.'): v for k, v in ck['model_state_dict'].items()}
    net = CoarseDynamics3D(latent_channels=8, action_dim=14, n_history=H, n_future=1, width=56, action_emb_dim=128, n_levels=3, film=True)
    net.load_state_dict(state)
    net = net.cuda().eval()
    mean, std = (torch.as_tensor(np.asarray(ck[k], np.float32)) for k in ('action_mean', 'action_std'))
    film = float(torch.stack([p.norm() for k, p in net.named_parameters() if k.startswith('film') and k.endswith('2.weight')]).mean())
    out[name] = dict(epoch=ck.get('epoch'), film=film, args={k: str(v) for k, v in (ck.get('args') or {}).items()}, **{s: score(net, mean, std, data[s]) for s in data})
    print(f"\n{name}: epoch {ck.get('epoch')}, action layers' weight norm {film:.3f}, std {[round(float(x), 3) for x in std]}")
    for s in data:
        r = out[name][s]
        for k in ('model', 'held', 'other', 'still'):
            print(f'  {s:5s} {k:6s}', ' '.join(f'{m} {r[f"{k}/{m}"]:.4f}' for m in ('box', 'shell', 'rest', 'moving', 'weighted')))
        print(f'  {s:5s} change of prediction in moving cells: last action held {r["response/held"]:.5f}, another clip\'s actions {r["response/other"]:.5f}', flush=True)
(root/'runs/world_sim/eval/diagnose.json').write_text(json.dumps(out, indent=1))
