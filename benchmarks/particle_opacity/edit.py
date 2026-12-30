"""Are particles separate, movable pieces? Edit saved latents, decode again, and count what follows.

usage: edit.py RUN...   (RUN is a folder in runs/particle_opacity4k/screen, or 4k_always / 4k_learned)

The object is the largest connected gripper (Box labels), or the largest connected piece above the table.
Its particles are the active ones centered within two voxels of it. They are moved ten voxels.
"""
import json
import os
import sys

import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree

names = sys.argv[1:]
from shared import presence, root, same_network, source_record

DATA = os.environ.get('EDIT_DATA', 'aloha')  # rlbench: runs from screen_rl, objects from rl_data.py.
RL = DATA == 'rlbench'
run = presence('dense', 'learned', DATA)
m = run.m
weights = same_network(run) if RL else run.base/'initial.pt'
from episode_reconstruction import SurfaceView
from losses import hide_above_table, slot_weights, split_occupancy

STEP, NEAR, ENOUGH = 10, 2, .05
same_cut = os.environ.get('EDIT_CUT')  # One cutoff for every model, in its own folders. Default: each model's best one.
ON = float(os.environ.get('EDIT_ON', .5))  # A particle counts as active above this presence. 0 = every particle that is not exactly off.
tail = (f'edit_cut{same_cut}' if same_cut else 'edit')+('' if ON == .5 else f'_on{ON:g}')+('_rl' if RL else '')
out = root/'runs/particle_opacity4k'/tail
sheets = root/'examples/particle_opacity'/tail
out.mkdir(parents=True, exist_ok=True)
sheets.mkdir(parents=True, exist_ok=True)
font = ImageFont.truetype(str(root.parent/'oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'), 17)


def xyz(v):
    return np.column_stack((v % 64, v//64 % 64, v//4096))


def flat(c):
    return c[:, 0]+64*c[:, 1]+4096*c[:, 2]


def largest(v):
    grid = np.zeros(64**3, bool)
    grid[v] = True
    parts = ndimage.label(ndimage.binary_dilation(grid.reshape(64, 64, 64)), np.ones((3, 3, 3)))[0].reshape(-1)[v]
    return v[parts == np.bincount(parts).argmax()]


def frames():
    if RL:
        from rl_data import BOUNDS, heldout
        for r in heldout():
            g = r['regions']
            objects = {k: g[k] for k in ('gripper', 'robot', 'object') if len(g.get(k, ())) >= (15 if k == 'object' else 30)}
            yield dict(r, objects=objects, labels={}, bounds=BOUNDS)
        return
    folder = root/'data/voxel_cache/aloha_rgb64_full'
    manifest = json.loads((folder/'manifest.json').read_text())
    visuals = root/'runs/aloha_presence4k/visuals/final'
    wanted = [(*key, dict(kmeans_kp=kp, kmeans_cov=cov), False) for key, kp, cov in torch.load(visuals/'validation_prior.pt', weights_only=True)]
    for task in manifest['task_order']:
        e = next(e for e in manifest['splits']['val']['episodes'] if e['task'] == task)
        wanted.append((task, e['episode'], e['frames']//2, torch.load(visuals/f'{task}_prior.pt', weights_only=True), True))
    paths = {(e['task'], e['episode']): folder/e['path'] for e in manifest['splits']['val']['episodes']}
    for task, ep, t, meta, example in wanted:
        off, ids, rgb = [np.load(paths[task, ep]/(k+'.npy'), mmap_mode='r') for k in ('offsets', 'indices', 'rgb')]
        v, color = ids[off[t]:off[t+1]].astype(np.int64), np.asarray(rgb[off[t]:off[t+1]], np.float32)
        level = v//4096
        lifted = v[level > np.bincount(level).argmax()+3]
        labels = {}
        if task == 'box':
            with h5py.File(root/'data/processed/box/val'/f'episode_{ep}.hdf5') as f:
                for k in ('gripper', 'robot'):
                    d = f['labels'][k+'/1']
                    shape = np.array(d.attrs['shape'])
                    pts = np.argwhere(np.unpackbits(d[t], count=int(shape.prod())).reshape(shape))
                    labels[k] = np.intersect1d(v, np.ravel_multi_index(np.floor((pts+.5)/shape*63).astype(int).T, (64,)*3))
        objects = {}
        if len(labels.get('gripper', ())) >= 30:
            objects['gripper'] = largest(labels['gripper'])
        if len(lifted) >= 30:
            objects['lifted'] = largest(lifted)
        yield dict(task=task, ep=ep, t=t, v=v, color=color, objects=objects, labels=labels, example=example,
                   meta={k: q.cuda() for k, q in meta.items()}, bounds=manifest['bounds_xyz'][task])


def volume(v, color):
    x = np.zeros((3, 64**3), np.float32)
    x[:, v] = color.T
    return torch.from_numpy(x.reshape(1, 3, 64, 64, 64)).cuda()


def direction(R, v):
    """The horizontal or upward move that stays in the grid and lands on the fewest occupied voxels."""
    full, best = set(v.tolist()), None
    for axis, sign in ((2, 1), (0, 1), (0, -1), (1, 1), (1, -1)):
        d = np.zeros(3, int)
        d[axis] = sign*STEP
        c = xyz(R)+d
        inside = ((c >= 0) & (c < 64)).all(1)
        bad = (~inside).sum()+sum(i in full for i in flat(c[inside]).tolist())
        if best is None or bad < best[0]:
            best = bad, d
    return best[1]


def load(name):
    long, table, extra = name.startswith('4k_'), False, {}
    if long:
        path, gate, loss, bounded, cut = root/f'runs/aloha_presence4k/dense/{name[3:]}/last.pt', name[3:], 'base', False, .4
    else:
        folder = root/'runs/particle_opacity4k'/os.environ.get('EDIT_GROUP', 'screen_rl' if RL else 'screen')/name
        s = json.loads((folder/'score.json').read_text())
        path, gate, loss, bounded, cut = folder/'last.pt', s['settings']['gate'], s['settings']['loss'], s['settings']['particle'] or s['settings'].get('bounded', False), s['cut']
        table = s['settings'].get('table', False)
        margin = s['settings'].get('margin', 3)
        extra = {k: s['settings'].get(k, False) for k in ('honest', 'block')}
    cut = float(same_cut) if same_cut else cut
    net = m.build('cuda')
    net.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'), strict=True)
    if gate == 'always':
        run.disable_presence(net)
    now = split_occupancy(net, bounded=bounded, **extra) if loss == 'voxel' else {}
    if table:
        hide_above_table(net, now, margin)
    dec = net.decoder_module
    inner = dec.composite_rgb

    def keep(a, rgb, on, *k):
        now['each'] = now['slot_occ'].clone() if loss == 'voxel' else rgb.norm(dim=2, keepdim=True)
        return inner(a, rgb, on, *k)
    dec.composite_rgb = keep
    return net.eval(), now, path, cut, loss


@torch.inference_mode()
def study(name, data):
    net, now, path, cut, loss = load(name)
    f = data[0]
    net(volume(f['v'], f['color']), meta=f['meta'], deterministic=True)  # Materializes the lazy projection.
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model'], strict=True)

    def decode(p, z=None, scale=None, features=None, on=None):
        now['up'] = p.get('up')  # The table height of the frame that p came from.
        pick = lambda new, key: p[key] if new is None else new.view_as(p[key])
        d = net.decode_all(pick(z, 'z'), pick(scale, 'z_scale'), pick(features, 'z_features'), pick(on, 'obj_on'), p['z_depth'],
                           p['z_bg_features'], p['z_context'])
        rec = d['rec_rgb'].float().reshape(3, -1)
        sure = now['occ'].reshape(-1) if loss == 'voxel' else rec.norm(dim=0)
        alpha = d['alpha_masks'].reshape(24, -1)
        each = slot_weights(alpha[None], now.get('honest'))[0]*now['each'].reshape(24, -1)
        return dict(rec=rec, sure=sure, hit=(sure >= cut).cpu().numpy(), each=each, clear=d['bg_mask'].reshape(-1))

    rows, pictures, scenes = [], [], []
    for i, f in enumerate(data):
        torch.manual_seed(42)
        x = volume(f['v'], f['color'])
        p = net(x, meta=f['meta'], deterministic=True)
        p['up'] = now.get('up')
        z, scale, feat, gate = p['z'].reshape(24, 3), p['z_scale'].reshape(24, 3), p['z_features'].reshape(24, -1), p['obj_on'].reshape(24)
        on = (gate > ON).cpu().numpy()
        base = decode(p)
        torch.testing.assert_close(base['rec'], p['rec_rgb'].float().reshape(3, -1), rtol=0, atol=1e-5)
        empty = decode(p, on=torch.zeros_like(gate))
        centers = ((z+1)*32-.5).cpu().numpy()
        level = f['v']//4096
        low = torch.as_tensor(f['v'][level <= np.bincount(level).argmax()+3], device='cuda')  # The table and what lies on it.
        total = p['alpha_masks'].reshape(24, -1).sum(0)
        scenes.append(dict(index=i, task=f['task'], gate=gate.cpu().tolist(), table=len(low), table_found=int((base['sure'][low] >= cut).sum()),
                           table_background=int((empty['sure'][low] >= cut).sum()), table_clear=float(base['clear'][low].mean()), all_clear=float(base['clear'].mean()),
                           weak=int(((total < .5) & (base['each'].sum(0) >= cut)).sum()), slots=int((base['each'].sum(0) >= cut).sum())))
        if f['labels'] and not f['example']:  # One label per observed voxel: gripper, arm, or the rest.
            kind = np.full(64**3, -1)
            kind[f['v']] = 0
            kind[f['labels']['robot']] = 1
            kind[f['labels']['gripper']] = 2
            top, owner = base['each'].max(0)
            mine = (kind >= 0) & base['hit'] & (top > base['clear']*empty['sure']).cpu().numpy()
            owner = owner.cpu().numpy()
            counts = np.array([[(mine & (owner == k) & (kind == c)).sum() for c in range(3)] for k in range(24)])
        else:
            counts = None
        for part, R in f['objects'].items():
            d = direction(R, f['v'])
            tree = cKDTree(xyz(R))
            near = on & (tree.query(centers)[0] <= NEAR)
            Rt = torch.as_tensor(R, device='cuda')
            share = base['each'][:, Rt].sum(1)
            share = (share/share.sum().clamp_min(1e-6)).cpu().numpy()
            order = np.sort(share)[::-1].cumsum()
            before = base['hit']
            held = R[before[R]]
            row = dict(index=i, task=f['task'], part=part, n=len(R), held=len(held), near=int(near.sum()), active=int(on.sum()),
                       in_background=int(empty['hit'][held].sum()), for80=int((order < .8).sum()+1), top_share=float(share.max()))
            where = np.zeros(64**3, bool)
            c = xyz(R)+d
            c = c[((c >= 0) & (c < 64)).all(1)]
            where[R] = where[flat(c)] = True
            zone = ndimage.binary_dilation(where.reshape(64, 64, 64), iterations=NEAR).reshape(-1)
            goal = np.zeros(64**3, bool)
            c = xyz(held)+d
            goal[flat(c[((c >= 0) & (c < 64)).all(1)])] = True
            leave, free = held[~goal[held]], np.flatnonzero(goal & ~before)
            move = torch.as_tensor(d/32, device='cuda', dtype=z.dtype)
            shown = {}
            for which, S in (('near', near), ('top1', share == share.max()), ('every', on & (share >= ENOUGH))):
                S = torch.as_tensor(S, device='cuda')
                q = decode(p, z=torch.where(S[:, None], z+move, z))
                after = q['hit']
                bg = (q['clear']*empty['sure'] > q['each'].sum(0)).cpu().numpy()
                stay = leave[after[leave]]
                far = np.flatnonzero(before & ~zone)
                row.update({f'{which}/count': int(S.sum()), f'{which}/leave': len(leave), f'{which}/stay': len(stay), f'{which}/stay_bg': int(bg[stay].sum()),
                            f'{which}/free': len(free), f'{which}/arrive': int(after[free].sum()),
                            f'{which}/far': len(far), f'{which}/lost': int((~after[far]).sum()), f'{which}/extra': int((after & ~before & ~zone).sum())})
                shown[which] = q
            if counts is not None and part == 'gripper':
                row['counts'] = counts.tolist()
            if part == 'gripper' or f['task'] != 'box':  # Really move the object in the input, then encode again.
                rest = ~np.isin(f['v'], R)
                c = xyz(R)+d
                keep = ((c >= 0) & (c < 64)).all(1)
                colors = f['color'][~rest]
                x2 = volume(np.r_[f['v'][rest], flat(c[keep])], np.r_[f['color'][rest], colors[np.argsort(np.argsort(R))][keep]])
                kp = f['meta']['kmeans_kp'].clone()
                pts = ((kp.reshape(64, 3).cpu().numpy())+1)*31.5
                hop = torch.as_tensor(tree.query(pts)[0] <= NEAR, device='cuda')
                kp = torch.where(hop[:, None], kp.reshape(64, 3)+torch.as_tensor(d/31.5, device='cuda', dtype=kp.dtype), kp.reshape(64, 3)).view_as(kp)
                torch.manual_seed(42)
                p2 = net(x2, meta=dict(kmeans_kp=kp, kmeans_cov=f['meta']['kmeans_cov']), deterministic=True)
                z2, f2, on2 = p2['z'].reshape(24, 3), p2['z_features'].reshape(24, -1), p2['obj_on'].reshape(24) > ON
                S = torch.as_tensor(near, device='cuda')
                if S.any() and on2.any() and on.sum() > 1:
                    gap, j = torch.cdist((z[S]+move)*32, z2[on2]*32).min(1)
                    matched = gap <= 3
                    spread = torch.pdist(feat[torch.as_tensor(on, device='cuda')]).mean()
                    change = (feat[S]-f2[on2][j]).norm(dim=1)/spread
                    row.update(track=int(S.sum()), tracked=int(matched.sum()), gaps=gap.cpu().tolist(), change=change[matched].cpu().tolist())
            rows.append(row)
            if f['example'] and (part == 'gripper' or f['task'] != 'box'):
                S = torch.as_tensor(near, device='cuda')
                pictures.append(dict(f=f, d=d, R=R, base=base, empty=empty, moved=shown['near'], every=shown['every'],
                                     gone=decode(p, on=gate*~S), count=int(S.sum()), many=row['every/count']))
                if part == 'gripper' and near.any():
                    k = int(np.where(near, share, -1).argmax())
                    one = torch.arange(24, device='cuda') == k
                    size = lambda s: torch.where(one[:, None], torch.logit((scale.sigmoid()*s).clamp(1e-4, 1-1e-4)), scale)
                    other = int(np.where(on & ~near, base['each'].sum(1).cpu().numpy(), -1).argmax())
                    swap = feat.clone()
                    swap[k] = feat[other]
                    single = [('Input', None), ('Reconstruction', base), ('position + 10 voxels', decode(p, z=torch.where(one[:, None], z+move, z))),
                              ('size x 0.5', decode(p, scale=size(.5))), ('size x 1.5', decode(p, scale=size(1.5))),
                              ('appearance from another', decode(p, features=swap)), ('presence = 0', decode(p, on=gate*~one))]
                    strip(name, f, single, sheets/f'{name}_one_particle.png', cut)
    sheet(name, pictures, cut)
    report(name, rows, cut, path, net, scenes)


def draw(view, rec, hit):
    return Image.fromarray(np.uint8(view.image(np.asarray(rec, np.float32).reshape(3, 64, 64, 64), hit)[0]*255)).resize((342, 342), Image.NEAREST)


def cpu(q):
    return q['rec'].cpu().numpy(), q['hit']


def strip(name, f, cells, path, cut):
    view = SurfaceView(64, f['bounds'])
    canvas = Image.new('RGB', (342*len(cells), 342+30), 'white')
    pen = ImageDraw.Draw(canvas)
    for j, (label, q) in enumerate(cells):
        rec, hit = cpu(q) if q else (volume(f['v'], f['color']).cpu().numpy().reshape(3, -1), np.isin(np.arange(64**3), f['v']))
        canvas.paste(draw(view, rec, hit), (j*342, 30))
        pen.text((j*342+6, 5), label, font=font, fill='#162e42')
    canvas.save(path)


def sheet(name, pictures, cut):
    canvas = Image.new('RGB', (342*7, 366*len(pictures)+50), 'white')
    pen = ImageDraw.Draw(canvas)
    for j, label in enumerate(('Input', 'Object to move (pink)', 'Reconstruction', 'Its particles moved', 'Every contributor moved', 'Its particles off', 'All off: background')):
        pen.text((j*342+6, 4), label+(f'\n{name}, cutoff {cut}' if j == 0 else ''), font=font, fill='#162e42')
    for i, s in enumerate(pictures):
        f = s['f']
        view = SurfaceView(64, f['bounds'])
        x, solid = volume(f['v'], f['color']).cpu().numpy().reshape(3, -1), np.isin(np.arange(64**3), f['v'])
        tint = x.copy()
        tint[:, s['R']] = .3*tint[:, s['R']]+.7*np.array([[.93], [.25], [.58]])
        for j, (rec, hit) in enumerate(((x, solid), (tint, solid), cpu(s['base']), cpu(s['moved']), cpu(s['every']), cpu(s['gone']), cpu(s['empty']))):
            canvas.paste(draw(view, rec, hit), (j*342, i*366+74))
        pen.text((3*342+6, i*366+52), f"{s['count']} particles, move xyz {s['d'].tolist()}", font=font, fill='#b0305c')
        pen.text((4*342+6, i*366+52), f"{s['many']} particles", font=font, fill='#b0305c')
    canvas.save(sheets/f'{name}.png')


def report(name, rows, cut, path, net, scenes):
    result = {}
    scored = [r for r in rows if not data[r['index']]['example']]
    if RL:
        from rl_data import SEEN, TASKS
        groups = [('gripper', 'push_buttons')]+[(k, t) for k in ('robot', 'object') for t in ('all', *TASKS)]
    else:
        SEEN, groups = (), [('gripper', 'box')]+[('lifted', t) for t in ('all', 'box', 'cloth', 'assembly', 'pusht')]
    for part, task in groups:
        g = [r for r in scored if r['part'] == part and (task == r['task'] or task == 'all' and r['task'] not in SEEN)]
        if not g:
            continue
        total = lambda k: sum(r[k] for r in g)
        s = dict(frames=len(g), found=total('held')/total('n'), background_alone=total('in_background')/max(1, total('held')),
                 no_particle=float(np.mean([r['near'] == 0 for r in g])), near=float(np.mean([r['near'] for r in g])),
                 for80=float(np.mean([r['for80'] for r in g])), active=float(np.mean([r['active'] for r in g])))
        for w in ('near', 'top1', 'every'):
            t = lambda k: total(f'{w}/{k}')
            s[w] = dict(count=t('count')/len(g), left_behind=t('stay')/max(1, t('leave')), left_in_background=t('stay_bg')/max(1, t('leave')),
                        arrived=t('arrive')/max(1, t('free')), rest_lost=t('lost')/max(1, t('far')), extra=t('extra')/max(1, t('far')))
        tr = [r for r in g if 'track' in r]
        if tr:
            change = np.concatenate([r['change'] for r in tr])
            s.update(tracked=sum(r['tracked'] for r in tr)/sum(r['track'] for r in tr), feature_change=float(np.median(change)) if len(change) else None)
        counts = [np.array(r['counts']) for r in g if 'counts' in r]
        if counts:
            c = np.concatenate(counts)
            c = c[c.sum(1) >= 10]
            grip = c[c[:, 2] > 0]
            s.update(purity=float(c.max(1).sum()/c.sum()), gripper_purity=float((grip[:, 2]*grip[:, 2]/grip.sum(1)).sum()/max(1, grip[:, 2].sum())), by_label=c.sum(0).tolist())
        result[f'{part}/{task}'] = s
    m.write_json(out/f'{name}.json', dict(model=name, path=str(path), cut=cut, job=m.job, source=source_record(net), step=STEP, near=NEAR, on=ON, groups=result, rows=rows, scenes=scenes))
    for k in ('gripper/push_buttons', 'robot/all', 'object/all') if RL else ('gripper/box', 'lifted/all'):
        print(name, k, json.dumps(result[k], default=float), flush=True)


data = list(frames())
print(len(data), 'frames', torch.cuda.get_device_name(), flush=True)
for name in names:
    study(name, data)
