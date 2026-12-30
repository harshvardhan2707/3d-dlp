"""Which slots supply foreground color at labeled voxels, on frozen checkpoints and fixed proposals.

usage: attribution.py NAME   (NAME is a key of MODELS)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from shared import load, presence, root, source_record

MODELS = {}
for arm in ('dense', 'sparse'):
    for gate in ('learned', 'always'):
        for data in ('rlbench', 'aloha'):
            MODELS[f'{data}4k_{arm}_{gate}'] = dict(arm=arm, gate=gate, data=data, path=f'runs/{data}_presence4k/{arm}/{gate}/last.pt')
for data in ('rlbench', 'aloha'):
    for blend in ('control', 'paper'):
        MODELS[f'{data}20k_{blend}'] = dict(arm='dense', gate='learned', data=data, paper=blend == 'paper',
                                             path=f'runs/multitask_blend20k/{data}/{blend}/epoch30.pt')
for name, gate, bounded in (('always_bounded', 'always', True), ('learned_bounded', 'learned', True),
                            ('always_seed', 'always', False), ('surface_rgb', None, None)):
    MODELS['aloha4k_dense_'+name] = dict(arm='dense', gate=gate, data='aloha', bounded=bounded,
                                          path=f'runs/particle_opacity4k/{name}/last.pt')

name = sys.argv[1]
# NAME@VARIANT:SEED replaces the cached proposals with fresh ones from fast.kmeans.
model_name, _, fresh = name.partition('@')
spec = MODELS[model_name]
if spec['gate'] is None:
    spec.update(json.loads((root/spec['path']).with_name('settings.json').read_text()))
run = presence(spec['arm'], spec['gate'], spec['data'])
m = run.m
from episode_reconstruction import SurfaceView

out = root/'runs/particle_opacity4k/attribution'/name
sheets = root/'examples/particle_opacity'/name
out.mkdir(parents=True, exist_ok=True)
sheets.mkdir(parents=True, exist_ok=True)
font = ImageFont.truetype(str(root.parent/'oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'), 20)
CUT = .25
axis = (torch.arange(64, device='cuda')+.5)/32-1
zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing='ij')
GRID = torch.stack((xx, yy, zz)).reshape(1, 3, -1)


def xyz(v):
    return np.column_stack((v % 64, v//64 % 64, v//4096))


def rlbench_frames():
    ds = m.Frames('test')
    ds.load()
    bounds = np.array([[-.6, -.65, .7], [1.2, .65, 1.85]])
    span = bounds[1]-bounds[0]
    with np.load(root/'runs/gripper_check/poses.npz') as f:
        poses = dict(f)
    codes = {}
    for ep in range(25):
        pure = np.load(root/f'runs/gripper_check/pure_{ep}.npy')
        with np.load(m.data/f'test_{ep:03}.npz') as f:
            for t, a, b in zip(f['frames'], f['offsets'][:-1], f['offsets'][1:]):
                codes[ep, int(t)] = pure[a:b]
    for i in ds.scored:
        ep, t = ds.keys[i]
        v, rgb = ds.rows[i]
        v = v.astype(np.int64)
        code = codes[ep, t]
        radius = np.linalg.norm(bounds[0]+(xyz(v)+.5)*span/63-poses[str(ep)][t, :3], axis=1)
        regions = dict(hand=v[(code == 35) & (radius < .16)], fingers=v[np.isin(code, [31, 34]) & (radius < .09)])
        meta = {k: x[i:i+1].cuda() for k, x in ds.prior.items()}
        yield 'push_buttons', ep, t, bounds, v, rgb, regions, meta, 'scored'


def aloha_frames():
    folder = root/'data/voxel_cache/aloha_rgb64_full'
    manifest = json.loads((folder/'manifest.json').read_text())
    visuals = root/'runs/aloha_presence4k/visuals/final'
    wanted = [(*key, dict(kmeans_kp=kp, kmeans_cov=cov), 'scored')
              for key, kp, cov in torch.load(visuals/'validation_prior.pt', weights_only=True)]
    for task in manifest['task_order']:
        ep = next(e for e in manifest['splits']['val']['episodes'] if e['task'] == task)
        wanted.append((task, ep['episode'], ep['frames']//2, torch.load(visuals/f'{task}_prior.pt', weights_only=True), 'example'))
    paths = {(e['task'], e['episode']): folder/e['path'] for e in manifest['splits']['val']['episodes']}
    for task, ep, t, meta, use in wanted:
        off, ids, rgb = [np.load(paths[task, ep]/(k+'.npy'), mmap_mode='r') for k in ('offsets', 'indices', 'rgb')]
        a, b = off[t:t+2]
        v = ids[a:b].astype(np.int64)
        regions = {}
        if task == 'box':
            with h5py.File(root/'data/processed/box/val'/f'episode_{ep}.hdf5') as f:
                for label in ('gripper', 'robot'):
                    ds = f['labels'][label+'/1']
                    shape = np.array(ds.attrs['shape'])
                    pts = np.argwhere(np.unpackbits(ds[t], count=int(shape.prod())).reshape(shape))
                    flat = np.ravel_multi_index(np.floor((pts+.5)/shape*63).astype(int).T, (64,)*3)
                    regions[label] = np.intersect1d(v, flat)
            regions['arm'] = np.setdiff1d(regions.pop('robot'), regions['gripper'])
        yield (task, ep, t, np.array(manifest['bounds_xyz'][task]), v, rgb[a:b],
               regions, {k: x.cuda() for k, x in meta.items()}, use)


def blend(alpha, rgb, raw, eps=1e-6):
    """The model's own compositor on selected voxels. alpha [24,V], rgb [24,3,V], raw background [3,V]."""
    fg = (rgb*(alpha/(alpha.sum(0)+eps))[:, None]).sum(0)
    if spec.get('paper'):
        fg = fg*alpha.sum(0).clamp(max=1)
    return fg, fg+raw*(1-alpha.sum(0).clamp(max=1))


def visible(rgb):
    return rgb.norm(dim=0) >= CUT


def measure(p, vox, target, span, on, centers, inside, base):
    """Attribute color at voxels vox to slots. Counts are stored so rows can be pooled."""
    ids = torch.as_tensor(vox, device='cuda')
    alpha = p['alpha_masks'].reshape(24, -1)[:, ids]
    rgb = p['rgb_obj'].reshape(24, 3, -1)[:, :, ids]
    fg, rec = p['dec_objects'].reshape(3, -1)[:, ids], p['rec_rgb'].reshape(3, -1)[:, ids]
    clear = p['bg_mask'].reshape(-1)[ids]
    raw = p['bg_rgb'].reshape(3, -1)[:, ids]
    pieces = rgb*(alpha/(alpha.sum(0)+1e-6))[:, None]
    if spec.get('paper'):
        pieces = pieces*(1-clear)
    torch.testing.assert_close(pieces.sum(0), fg, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(fg+clear*raw, rec, rtol=1e-4, atol=1e-5)
    tree = cKDTree(xyz(vox)*span/63)
    near = {k: tree.query(c*span/63)[0] <= .05 for k, c in centers.items()}
    close = torch.as_tensor(near['refined'], device='cuda')
    seen = visible(fg)
    total = alpha.sum(0)
    err = rec-target
    row = dict(base, n=len(vox), input_visible=int(visible(target).sum()), fg_visible=int(seen.sum()),
               fg_and_input_visible=int((seen & visible(target)).sum()),
               rec_visible=int(visible(rec).sum()), rec_and_input_visible=int((visible(rec) & visible(target)).sum()),
               bg_visible=int(visible(raw*clear).sum()), raw_bg_visible=int(visible(raw).sum()),
               opaque50=int((total >= .5).sum()), opaque25=int((total >= .25).sum()),
               fg_visible_below50=int((seen & (total < .5)).sum()), fg_visible_below05=int((seen & (total < .05)).sum()),
               sq_error=float(err.square().sum()), sq_brightness=float(3*err.mean(0).square().sum()),
               abs_error=float(err.abs().sum()), sum_input=float(target.sum()), sum_rec=float(rec.sum()),
               sum_fg=float(fg.sum()), sum_bg=float((raw*clear).sum()), sum_opacity=float(total.clamp(max=1).sum()))
    for k in near:
        row['near_'+k] = bool(near[k].any())
    row['near_active'] = bool((near['refined'] & on.cpu().numpy()).any())
    # Color mass by slot property. The eight products partition all foreground color.
    mass = pieces.sum(1)
    box = inside[:, ids]
    for a, on_mask in (('on', on), ('off', ~on)):
        for b, near_mask in (('near', close), ('far', ~close)):
            pick = (on_mask & near_mask)[:, None]
            row[f'mass_{a}_{b}_in'] = float((mass*(pick & box)).sum())
            row[f'mass_{a}_{b}_out'] = float((mass*(pick & ~box)).sum())
    row['fg_visible_from_near_active'] = int(visible(pieces[on & close].sum(0)).sum())
    row['fg_visible_from_active'] = int(visible(pieces[on].sum(0)).sum())
    row['fg_visible_from_own_box'] = int(visible((pieces*box[:, None]).sum(0)).sum())
    # Counterfactual replays of the compositor, same decoded slots.
    drop_fg, drop_rec = blend(alpha*on[:, None], rgb, raw)
    weighted = (fg if spec.get('paper') else fg*(1-clear))
    for key, f, r in (('drop_off', drop_fg, drop_rec), ('opacity_weighted', weighted, weighted+clear*raw)):
        row[key+'_fg_visible'] = int(visible(f).sum())
        row[key+'_sq_error'] = float((r-target).square().sum())
    return row


def tile(view, vol, mask, pen=None):
    img = Image.fromarray(np.uint8(view.image(vol, mask)[0].clip(0, 1)*255)).resize((456, 456), Image.NEAREST)
    if pen:
        pen(ImageDraw.Draw(img))
    return img


def sheet(p, obs, mask, bounds, regions, title, path, meta, on):
    get = lambda k, n: p[k].reshape(n, -1).float().cpu().numpy()
    view = SurfaceView(64, bounds)
    view.rgb_threshold = CUT
    rec, fg, raw = get('rec_rgb', 3), get('dec_objects', 3), get('bg_rgb', 3)
    clear = get('bg_mask', 1)
    dots = {k: (c+1)*31.5 for k, c in (('all', meta['kmeans_kp'].reshape(64, 3).cpu().numpy()),
                                       ('kept', get('z_base', 24)), ('final', get('z', 24)))}
    half = p['z_scale'].sigmoid().reshape(24, 3).cpu().numpy()*31.5
    on = on.cpu().numpy()

    def pen(d):
        at = lambda c: view.project(c[:, ::-1].T).T*2+1
        for u, w in at(dots['all']):
            d.rectangle((u-2, w-2, u+2, w+2), fill='#ff9a1f')
        for u, w in at(dots['kept']):
            d.ellipse((u-5, w-5, u+5, w+5), outline='#00a5d8', width=2)
        corner = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        for c, h in zip(dots['final'][on], half[on]):
            q = at(c+corner*h)
            for i in range(8):
                for j in range(i):
                    if (corner[i] != corner[j]).sum() == 1:
                        d.line((*q[i], *q[j]), fill='#7a3cc2', width=1)
        for u, w in at(dots['final'][on]):
            d.line((u-5, w-5, u+5, w+5), fill='#e0115f', width=3)
            d.line((u-5, w+5, u+5, w-5), fill='#e0115f', width=3)
    lit = obs.copy()
    if regions:
        ids = regions.get('gripper', regions.get('hand'))
        lit[:, ids] = .45*lit[:, ids]+.55*np.array([[.93], [.25], [.58]])
    cells = [('Observed RGB (label tinted)', lit, mask, None), ('Full reconstruction', rec, mask, None),
             ('Foreground contribution', fg, mask, None), ('Total slot opacity (white = 1)', np.repeat(1-clear, 3, 0), mask, None),
             (f'64 orange, 24 blue, {on.sum()} active', obs, mask, pen), ('Raw background', raw, mask, None),
             ('Masked background', raw*clear, mask, None), ('Reconstruction, RGB norm ≥ 0.25', rec, None, None)]
    canvas = Image.new('RGB', (4*456, 2*490+34), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), title+'   |   first seven panels: every observed voxel, no cutoff', font=font, fill='#162e42')
    for i, (label, vol, keep, mark) in enumerate(cells):
        x, y = i % 4*456, 34+i//4*490
        draw.text((x+8, y+4), label, font=font, fill='#162e42')
        canvas.paste(tile(view, vol, keep, mark), (x, y+34))
    canvas.save(path)


@torch.inference_mode()
def forward(net, v, rgb, meta):
    obs = np.zeros((3, 64**3), np.float32)
    obs[:, v] = np.asarray(rgb).T
    x = torch.from_numpy(obs.reshape(1, 3, 64, 64, 64)).cuda()
    if fresh:
        torch.manual_seed(int(fresh.split(':')[1])+int(v.sum()) % 100003)
        meta['kmeans_kp'], meta['kmeans_cov'] = net.prior_module.encode_prior(x)
    torch.manual_seed(42)
    return obs, net(x, meta=meta, deterministic=True)


@torch.inference_mode()
def main():
    net, step = load(run, root/spec['path'], spec.get('bounded'), spec.get('paper'))
    if fresh:
        from fast import kmeans
        kmeans(net, fresh.split(':')[0])
    print(name, 'step', step, source_record(net), torch.cuda.get_device_name(), flush=True)
    frames = list(rlbench_frames() if spec['data'] == 'rlbench' else aloha_frames())
    rows, scenes = [], []
    for i, (task, ep, t, bounds, v, rgb, regions, meta, use) in enumerate(frames):
        obs, p = forward(net, v, rgb, meta)
        gate = p['obj_on'].reshape(24)
        on = gate > .5
        if spec['gate'] == 'always':
            assert (gate == 1).all()
        z = p['z'].reshape(24, 3)
        inside = ((GRID-z[:, :, None]).abs() <= p['z_scale'].sigmoid().reshape(24, 3, 1)).all(1)
        mask = np.zeros(64**3, bool)
        mask[v] = True
        if use == 'example' or (task, ep, t) == ('push_buttons', 5, 55):
            sheet(p, obs, mask, bounds, regions, f'{name}   {task} episode {ep} frame {t}', sheets/f'{task}_example.png', meta, on)
        if use != 'scored':
            continue
        span = bounds[1]-bounds[0]
        centers = dict(proposals=(meta['kmeans_kp'].reshape(64, 3).cpu().numpy()+1)*31.5,
                       kept=(p['z_base'].reshape(24, 3).cpu().numpy()+1)*31.5, refined=(z.cpu().numpy()+1)*31.5)
        base = dict(index=i, task=task, episode=ep, frame=t, active=int(on.sum()))
        # Heuristic table: within two voxels of the most populated horizontal slice.
        level = v//4096
        regions = dict(regions, surface=v, table=v[abs(level-np.bincount(level).argmax()) <= 2])
        target = torch.from_numpy(obs).cuda()
        for part, ids in regions.items():
            if len(ids):
                rows.append(measure(p, ids, target[:, torch.as_tensor(ids, device='cuda')], span, on, centers, inside, dict(base, region=part)))
        alpha = p['alpha_masks'].reshape(24, -1)
        hit = p['rec_rgb'].reshape(3, -1).norm(dim=0)
        truth, geom = target.norm(dim=0), torch.from_numpy(mask).cuda()
        scene = dict(base, outside_box_alpha=float((alpha*~inside).sum()/alpha.sum()), saturated=float((alpha.sum(0) >= 1).float().mean()),
                     box_union=float(inside.any(0).float().mean()))
        for c in (.10, .25):
            a, b = hit >= c, truth >= c
            scene.update({f'iou_{c}': float((a & b).sum()/(a | b).sum()), f'precision_{c}': float((a & geom).sum()/a.sum().clamp(min=1)),
                          f'recall_{c}': float((a & geom).sum()/geom.sum())})
        scenes.append(scene)
    summary = {}
    groups = defaultdict(list)
    for r in rows:
        groups[r['task']+'/'+r['region']].append(r)
    for key, group in groups.items():
        n = sum(r['n'] for r in group)
        tot = lambda k: sum(r[k] for r in group)
        s = dict(frames=len(group), voxels=n)
        s.update({k: tot(k) for k in group[0] if k.startswith('near_')})
        s.update({k: tot(k)/n for k in group[0] if k.endswith('visible') or 'visible_' in k or k.startswith('opaque')})
        seen = max(1, tot('input_visible'))
        s.update(fg_recall_of_visible_input=tot('fg_and_input_visible')/seen, rec_recall_of_visible_input=tot('rec_and_input_visible')/seen)
        s.update({k.replace('sq_', 'mse_'): tot(k)/(3*n) for k in ('sq_error', 'sq_brightness', 'drop_off_sq_error', 'opacity_weighted_sq_error')})
        s.update(mae=tot('abs_error')/(3*n), brightness_share=tot('sq_brightness')/tot('sq_error'), mean_opacity=tot('sum_opacity')/n)
        s.update({'mean_'+k: tot('sum_'+k)/(3*n) for k in ('input', 'rec', 'fg', 'bg')})
        color = sum(tot(k) for k in group[0] if k.startswith('mass_'))
        s.update({k.replace('mass_', 'share_'): tot(k)/max(color, 1e-9) for k in group[0] if k.startswith('mass_')})
        summary[key] = s
    grids = {}
    for task in sorted({s['task'] for s in scenes}):
        g = [s for s in scenes if s['task'] == task]
        grids[task] = {k: float(np.mean([s[k] for s in g])) for k in g[0] if k not in ('index', 'task', 'episode', 'frame')}
    m.write_json(out/'rows.json', rows)
    m.write_json(out/'summary.json', dict(model=name, step=step, spec=spec, source=source_record(net), regions=summary, scenes=grids))
    # Failures: labeled frames with the least of their visible input recovered in foreground.
    main_part = 'hand' if spec['data'] == 'rlbench' else 'gripper'
    ranked = sorted((r for r in rows if r['region'] == main_part and r['input_visible'] >= 20),
                    key=lambda r: r['fg_and_input_visible']/r['input_visible'])
    for tag, r in [('worst', ranked[0]), ('median', ranked[len(ranked)//2]), ('best', ranked[-1])]:
        task, ep, t, bounds, v, rgb, regions, meta, _ = frames[r['index']]
        obs, p = forward(net, v, rgb, meta)
        mask = np.zeros(64**3, bool)
        mask[v] = True
        share = r['fg_and_input_visible']/r['input_visible']
        sheet(p, obs, mask, bounds, regions, f'{name}   {tag}: {task} episode {ep} frame {t}, {share:.0%} of visible {main_part} in foreground',
              sheets/f'{task}_{tag}.png', meta, p['obj_on'].reshape(24) > .5)
    print(json.dumps(summary[f"{'push_buttons' if spec['data'] == 'rlbench' else 'box'}/{main_part}"]), json.dumps(grids), flush=True)


main()
