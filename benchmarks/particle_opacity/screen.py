"""Short matched trainings that change one thing at a time, scored the same way.

usage: screen.py NAME [--gate always|learned] [--loss base|voxel] [--render] [--particle] [--wide]
                 [--lr X] [--seed-offset N] [--intensity W --empty W] [--updates N] [--overfit N]
"""
import argparse
import json
import os
import time

import h5py
import numpy as np
import torch

from shared import presence, root, same_network, source_record

a = argparse.ArgumentParser()
a.add_argument('name')
a.add_argument('--gate', choices=('always', 'learned'), default='always')
a.add_argument('--loss', choices=('base', 'voxel'), default='base')
a.add_argument('--render', action='store_true')
a.add_argument('--particle', action='store_true')
a.add_argument('--wide', action='store_true')
a.add_argument('--table', action='store_true', help='keep the background out of everything above the table')
a.add_argument('--bounded', action='store_true', help='stop slot opacity at the box edge')
a.add_argument('--honest', action='store_true', help='presence and opacity really fade a slot')
a.add_argument('--block', action='store_true', help='the background cannot draw above the table at all')
a.add_argument('--margin', type=int, default=3, help='voxels above the table that the background may still draw')
a.add_argument('--lift', type=float, default=1., help='weight of occupied voxels above the table in the voxel loss')
a.add_argument('--data', choices=('aloha', 'rlbench'), default='aloha')
a.add_argument('--lr', type=float, default=8e-5)
a.add_argument('--seed-offset', type=int, default=0)
a.add_argument('--intensity', type=float, default=0.)
a.add_argument('--empty', type=float, default=0.)
a.add_argument('--bf16', action='store_true')
a.add_argument('--updates', type=int, default=2000)
a.add_argument('--overfit', type=int, default=0)
a.add_argument('--group', default='screen')
a.add_argument('--rescore', action='store_true', help='score the saved weights again without training')
a = a.parse_args()
folder = root/'runs/particle_opacity4k'/a.group/a.name
if a.rescore:  # Take every other option from the run itself.
    scored = folder/'score.json'
    old = json.loads(scored.read_text()) if scored.exists() else \
        dict(settings=json.loads((folder/'settings.json').read_text()), seconds=0., history=[])
    vars(a).update({k: v for k, v in old['settings'].items() if k in vars(a) and k != 'rescore'})
split = a.loss == 'voxel'
LEVEL = 0 if a.data == 'rlbench' else 1  # The ALOHA table is noisy and spans two height levels.
assert split or not (a.render or a.particle or a.table or a.bounded or a.honest or a.block)
assert a.table or not a.block

run = presence('dense', a.gate, a.data)
m = run.m
weights = run.base/'initial.pt' if a.data == 'aloha' else same_network(run)
from decomposition import assign, scores as decomposition, watch
from fast import gpu_batches, separable_paste
from fit import extra_rgb_loss
from losses import above_table, hide_above_table, table_loss, particle_loss, project, render_loss, split_occupancy, voxel_loss

torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
out = folder
# A job that Slurm restarted begins again in its own unfinished folder. Finished weights are never replaced.
restarted = int(os.environ.get('SLURM_RESTART_COUNT', 0)) > 0 and not (out/'last.pt').exists()
out.mkdir(parents=True, exist_ok=a.rescore or restarted)
m.out = out
if a.wide:  # Multiples of 8 would switch the encoder and decoder heads to a different design.
    m.cfg.update(learned_feature_dim=30, learned_bg_feature_dim=94)

ds = run.dataset()
gpu_batches(ds)
assert not a.overfit or a.data == 'aloha'
if a.overfit:
    pool = [t*1000+j*1000//(a.overfit//4) for j in range(a.overfit//4) for t in range(4)]
else:
    pool = list(range(4000))
net = m.build('cuda')
start = torch.load(weights, weights_only=True, map_location='cpu')
if a.wide:
    have = net.state_dict()
    assert have.keys() == start.keys()
    print('fresh weights for', [k for k in have if have[k].shape != start[k].shape])
    start = {k: v if v.shape == have[k].shape else have[k] for k, v in start.items()}
net.load_state_dict(start, strict=True)
if a.gate == 'always':
    run.disable_presence(net)
separable_paste(net)
now = split_occupancy(net, bounded=a.particle or a.bounded, honest=a.honest, block=a.block) if split else None
if a.table:
    hide_above_table(net, now, a.margin)
seen_by = now if split else {}
m.seed()


elbo = net.calc_elbo


def full_precision_elbo(x, output, **k):
    with torch.autocast('cuda', enabled=False):
        return elbo(x, {n: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for n, v in output.items()}, **k)


net.calc_elbo = full_precision_elbo


def objective(x, mask, meta, warmup):
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=a.bf16):
        p = net(x, meta=meta, gt_occ_mask=mask, warmup=warmup, with_loss=True, beta_kl=m.cfg['beta_kl'],
                kl_balance=m.cfg['kl_balance'], beta_rec=1., beta_obj=m.cfg['beta_obj'])
    parts = p['loss_dict']
    if not split:
        value = parts['loss']
        if a.intensity or a.empty:
            value = value+extra_rgb_loss(p, x, mask, a.intensity, a.empty)
        return value, p
    solid, rec = mask[:, None].float(), p['rec_rgb'].float()
    fit = voxel_loss(now['occ'], rec, x, solid, a.lift, LEVEL)
    if a.render:
        fit = fit+render_loss(now['occ'], rec, x, solid)
    if a.particle:
        fit = fit+particle_loss(now, x, solid)
    if a.table:
        fit = fit+table_loss(now, x, a.margin)
    value = fit/len(x)/64+m.cfg['beta_kl']*parts['kl']+m.cfg['beta_obj']*parts['loss_obj_reg']+1e-3*parts['alpha_sparsity']
    return value, p


x, mask, meta = ds.batch([0, 1], 'cuda')
with torch.no_grad():
    net.eval()  # Materializes the lazy decoder projection before Adam is built.
    objective(x, mask, meta, False)
if a.rescore:
    net.load_state_dict(torch.load(out/'last.pt', weights_only=True, map_location='cpu')['model'], strict=True)
    seconds, history = old['seconds'], old['history']
else:
    m.write_json(out/'settings.json', dict(vars(a), source=source_record(net), gpu=torch.cuda.get_device_name(), job=m.job, frames=len(pool),
                 parameters=sum(p.numel() for p in net.parameters())))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=m.cfg['adam_betas'], eps=m.cfg['adam_eps'], weight_decay=m.cfg['weight_decay'])
    net.train()
    step, epoch, clock, history = 0, 0, time.time(), []
    while step < a.updates:
        # The first epochs repeat the frame order and random seeds of the 6,000-update runs.
        order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(43+epoch)).tolist()
        epoch += 1
        for j in range(0, len(pool), 8):
            step += 1
            torch.manual_seed(420000+step+a.seed_offset)
            opt.zero_grad(set_to_none=True)
            for k in (0, 4):
                x, mask, meta = ds.batch([pool[i] for i in order[j+k:j+k+4]], 'cuda')
                value, p = objective(x, mask, meta, step <= (100 if a.overfit else 500))
                assert torch.isfinite(value)
                (value/2).backward()
                active = float((p['obj_on'].detach() > .5).float().sum())/len(x) if step % 100 == 0 else 0
                del p
            opt.step()
            if step % 100 == 0:
                history.append(dict(step=step, loss=float(value.detach()), active=active, seconds=time.time()-clock))
                print(history[-1], flush=True)
            if step == a.updates:
                break
    seconds = time.time()-clock
    m.save(dict(model=net.state_dict(), step=step), out/'last.pt')


def validation():
    """The 200 scored frames with gripper and arm labels, then one fixed example per task."""
    folder = root/'data/voxel_cache/aloha_rgb64_full'
    manifest = json.loads((folder/'manifest.json').read_text())
    visuals = root/'runs/aloha_presence4k/visuals/final'
    wanted = [(*key, dict(kmeans_kp=kp, kmeans_cov=cov), None) for key, kp, cov in torch.load(visuals/'validation_prior.pt', weights_only=True)]
    for task in manifest['task_order']:
        e = next(e for e in manifest['splits']['val']['episodes'] if e['task'] == task)
        wanted.append((task, e['episode'], e['frames']//2, torch.load(visuals/f'{task}_prior.pt', weights_only=True), task))
    paths = {(e['task'], e['episode']): folder/e['path'] for e in manifest['splits']['val']['episodes']}
    for task, ep, t, meta, example in wanted:
        off, ids, rgb = [np.load(paths[task, ep]/(k+'.npy'), mmap_mode='r') for k in ('offsets', 'indices', 'rgb')]
        lo, hi = off[t:t+2]
        v, regions = ids[lo:hi].astype(np.int64), {}
        if task == 'box':
            with h5py.File(root/'data/processed/box/val'/f'episode_{ep}.hdf5') as f:
                for label in ('gripper', 'robot'):
                    d = f['labels'][label+'/1']
                    shape = np.array(d.attrs['shape'])
                    pts = np.argwhere(np.unpackbits(d[t], count=int(shape.prod())).reshape(shape))
                    regions[label] = np.intersect1d(v, np.ravel_multi_index(np.floor((pts+.5)/shape*63).astype(int).T, (64,)*3))
            regions['arm'] = np.setdiff1d(regions.pop('robot'), regions['gripper'])
        obs = np.zeros((3, 64**3), np.float32)
        obs[:, v] = np.asarray(rgb[lo:hi]).T
        solid = np.zeros(64**3, bool)
        solid[v] = True
        yield task, torch.from_numpy(obs.reshape(1, 3, 64, 64, 64)).cuda(), torch.from_numpy(solid.reshape(1, 64, 64, 64)).cuda(), \
            {k: q.cuda() for k, q in meta.items()}, regions, example


def rl_validation():
    from rl_data import heldout
    for r in heldout():
        x = torch.zeros(1, 3, 64**3, device='cuda')
        v = torch.as_tensor(r['v'], device='cuda')
        x[0, :, v] = torch.as_tensor(r['color'], device='cuda').T
        solid = torch.zeros(1, 64**3, dtype=torch.bool, device='cuda')
        solid[0, v] = True
        yield r['task'], x.view(1, 3, 64, 64, 64), solid.view(1, 64, 64, 64), r['meta'], r['regions'], r['task'] if r['example'] else None


SEEN = ('open_drawer', 'reach_and_drag', 'turn_tap') if a.data == 'rlbench' else ()  # No held-out episodes: left out of 'all'.
CUTS = (.03, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9)


@torch.inference_mode()
def score(frames):
    net.eval()
    watch(net, seen_by, a.honest)
    rows = []
    axis = (torch.arange(64, device='cuda')+.5)/32-1
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing='ij')
    grid = torch.stack((xx, yy, zz)).reshape(1, 3, -1)
    for task, x, mask, meta, regions, example in frames:
        torch.manual_seed(42)
        p = net(x, meta=meta, deterministic=True)
        rec = p['rec_rgb'].float()
        sure = now['occ'] if split else rec.norm(dim=1, keepdim=True)
        if example:
            np.savez_compressed(out/f'{example}.npz', rec=rec[0].half().cpu(), sure=sure[0, 0].half().cpu(), target=x[0].half().cpu(), mask=mask[0].cpu(),
                                owned=(1-p['bg_mask'])[0, 0].half().cpu())
            continue
        truth = mask[:, None]
        flat, goal = rec.reshape(3, -1), x.reshape(3, -1)
        row = dict(task=task, active=float((p['obj_on'] > .5).sum()))
        want, _ = project(truth.float(), x)
        up = above_table(x, LEVEL)
        for c in CUTS:
            hit = sure >= c
            image, _ = project(hit.float(), rec)
            seen = torch.stack([(hit | truth).any(d) for d, _ in ((2, 0), (3, 0), (3, 0), (4, 0), (4, 0))], 1)
            err = ((image-want).square()*seen).sum()/(3*seen.sum())
            row[f'size@{c}'] = float((hit & up).sum()/(truth & up).sum().clamp(min=1))  # Drawn volume above the table, 1 = right size.
            row[f'iou_up@{c}'] = float((hit & truth & up).sum()/((hit | truth) & up).sum().clamp(min=1))
            row[f'iou@{c}'] = float((hit & truth).sum()/(hit | truth).sum())
            row[f'render_psnr@{c}'] = float(-10*err.log10())
        z, half = p['z'].reshape(24, 3), p['z_scale'].sigmoid().reshape(24, 3)
        alpha = p['alpha_masks'].reshape(24, -1)
        inside = ((grid-z[:, :, None]).abs() <= half[:, :, None]).all(1)
        own = (alpha*inside).sum(0)/(alpha.sum(0)+1e-6)*(1-p['bg_mask'].reshape(-1))
        seen = mask.reshape(-1).nonzero()[:, 0]
        labels = np.full(64**3, -1)
        for k, part in enumerate(('object', 'robot', 'arm', 'gripper')):  # The gripper is part of the robot, so it comes last.
            if part in regions:
                labels[regions[part]] = k
        for rule, slot in assign(p, seen_by).items():
            row.update({f'{rule}_{k}': q for k, q in decomposition(slot[seen].cpu().numpy(), labels[seen.cpu().numpy()], up.reshape(-1)[seen].cpu().numpy()).items()})
        for part, ids in dict(regions, surface=mask.reshape(-1).nonzero()[:, 0]).items():
            ids = torch.as_tensor(ids, device='cuda')
            if len(ids):
                e = flat[:, ids]-goal[:, ids]
                row.update({f'{part}/n': len(ids), f'{part}/sq': float(e.square().sum()), f'{part}/abs': float(e.abs().sum()),
                            f'{part}/rgb': float(flat[:, ids].sum()), f'{part}/target': float(goal[:, ids].sum()), f'{part}/own': float(own[ids].sum())})
                for c in CUTS:
                    row[f'{part}/found@{c}'] = int((sure.reshape(-1)[ids] >= c).sum())
                    e = flat[:, ids]*(sure.reshape(-1)[ids] >= c)-goal[:, ids]
                    row[f'{part}/shown_sq@{c}'] = float(e.square().sum())
        rows.append(row)
    result = {}
    for group in ('all', *sorted({r['task'] for r in rows})):
        g = [r for r in rows if r['task'] == group or group == 'all' and r['task'] not in SEEN]
        s = {k: float(np.mean([r[k] for r in g if k in r])) for k in sorted(set().union(*g)) if '/' not in k and k != 'task'}
        for part in ('surface', 'gripper', 'arm', 'fingers', 'robot', 'object'):
            h = [r for r in g if f'{part}/n' in r]
            if h:
                n = sum(r[f'{part}/n'] for r in h)
                for k in [k for k in h[0] if k.startswith(part+'/') and not k.endswith('/n')]:
                    per = n if 'own' in k or 'found' in k else 3*n
                    s[k] = sum(r[k] for r in h)/per
        result[group] = s
    # One display cutoff per model, chosen by mean IoU, so no arm is judged at a cutoff that suits another.
    cut = max(CUTS, key=lambda c: result['all'][f'iou@{c}'])
    return dict(cut=cut, groups=result)


def training_frames():
    for i in pool:
        x, mask, meta = ds.batch([i], 'cuda')
        yield ds.keys[i][0], x, mask, meta, {}, None


report = dict(settings=vars(a), seconds=seconds, history=history, **score(training_frames() if a.overfit else rl_validation() if a.data == 'rlbench' else validation()))
m.write_json(out/('rescore.json' if a.rescore and (out/'score.json').exists() else 'score.json'), report)
s, c = report['groups']['all'], report['cut']
print(a.name, 'cut', c, {k: round(s[k], 4) for k in s if '@' not in k or k.endswith(f'@{c}')}, flush=True)
