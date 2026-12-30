"""How does a moving object reach the background, and what do size, look and presence edits change?

usage: leak.py RUN...   (no training; same frames and models as edit.py)

Two paths feed the background latent: the background encoder, which sees the input with a fixed cube cut out
at each particle, and the transformer, which adds a correction after seeing every particle and the full image.
Each path is given the edited input (object moved, or erased) while the other keeps the original one.
Also writes the four example scenes per model for the browser demo, with reference edits to check it against.
"""
import base64
import json
import sys

import numpy as np
import torch

demo_only = '--demo' in sys.argv  # Only the four example scenes, leaving the saved measurements alone.
names = [n for n in sys.argv[1:] if n != '--demo']
sys.argv = sys.argv[:1]
import edit
if demo_only:
    edit.data = [f for f in edit.data if f['example']]
from losses import slot_weights
from edit import NEAR, ON, direction, flat, load, m, ndimage, cKDTree, root, volume, xyz
from shared import source_record

out = root/'runs/particle_opacity4k/leak'
web = root/'runs/particle_opacity4k/demo'
out.mkdir(parents=True, exist_ok=True)
(web/'data').mkdir(parents=True, exist_ok=True)
FIXED = .25  # The display cutoff used for every model.
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


@torch.inference_mode()
def study(name):
    net, now, path, cut, loss = load(name)
    f = edit.data[0]
    net(volume(f['v'], f['color']), meta=f['meta'], deterministic=True)
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model'], strict=True)
    enc, dec = net.encoder_module, net.decoder_module
    seen = {}
    enc.bg_encoder.register_forward_pre_hook(lambda mod, a: seen.update(mask=a[1].detach()))
    enc.particle_inter_enc.register_forward_hook(lambda mod, a, o: seen.update(masked=a[6].detach(), full=o['z_bg_features'].detach()))
    patches = {}
    dec.particle_dec.register_forward_hook(lambda mod, a, o: patches.update(p=o.detach()))
    if name == names[0]:
        print(dec.particle_dec, flush=True)

    def decode(p, z=None, scale=None, features=None, on=None, bg=None):
        now['up'] = p.get('up')
        pick = lambda new, key: p[key] if new is None else new.view_as(p[key])
        d = net.decode_all(pick(z, 'z'), pick(scale, 'z_scale'), pick(features, 'z_features'), pick(on, 'obj_on'), p['z_depth'],
                           pick(bg, 'z_bg_features'), p['z_context'])
        rec = d['rec_rgb'].float().reshape(3, -1)
        sure = now['occ'].reshape(-1) if loss == 'voxel' else rec.norm(dim=0)
        alpha = d['alpha_masks'].reshape(24, -1)
        share = slot_weights(alpha[None], now.get('honest'))[0]
        return dict(rec=rec, sure=sure, each=share*now['each'].reshape(24, -1), clear=d['bg_mask'].reshape(-1))

    def encode(x, meta):
        torch.manual_seed(42)
        p = net(x, meta=meta, deterministic=True)
        p['up'] = now.get('up')
        return p, seen['masked'].clone(), (seen['full']-seen['masked']).clone(), seen['mask'].clone()

    rows, feats, scenes = [], [], []
    for i, f in enumerate(edit.data):
        x = volume(f['v'], f['color'])
        p, first, second, mask = encode(x, f['meta'])
        z, scale, feat, gate = p['z'].reshape(24, 3), p['z_scale'].reshape(24, 3), p['z_features'].reshape(24, -1), p['obj_on'].reshape(24)
        off = torch.zeros_like(gate)
        torch.testing.assert_close((first+second).reshape(-1), p['z_bg_features'].reshape(-1), rtol=0, atol=1e-5)
        base = decode(p)
        torch.testing.assert_close(base['rec'], p['rec_rgb'].float().reshape(3, -1), rtol=0, atol=1e-5)
        pasted = patches['p'].reshape(24, -1, 8, 8, 8).float().cpu().numpy()
        empty = decode(p, on=off)
        on = gate > ON
        feats.append(feat[on].cpu())
        centers, half = ((z+1)*32-.5).cpu().numpy(), scale.sigmoid().cpu().numpy()*32
        grid = np.stack(np.meshgrid(*[np.arange(64)]*3, indexing='ij'))[::-1].reshape(3, -1)  # x, y, z per flat index
        inside = [(np.abs(grid-c[:, None]) <= h[:, None]).all(0) for c, h in zip(centers, half)]
        boxes = np.any([b for b, o in zip(inside, on.tolist()) if o] or [np.zeros(64**3, bool)], 0)
        cubes = mask.reshape(-1).cpu().numpy() < .5
        for part, R in f['objects'].items():
            d = direction(R, f['v'])
            tree = cKDTree(xyz(R))
            near = on.cpu().numpy() & (tree.query(centers)[0] <= NEAR)
            row = dict(index=i, task=f['task'], part=part, n=len(R), hidden_now=int(cubes[R].sum()), in_boxes=int(boxes[R].sum()))
            Rt = torch.as_tensor(R, device='cuda')
            # Slot-only confidence for occupancy models; for the old loss the brightness of the slot mixture alone.
            alone = base['each'].sum(0) if loss == 'voxel' else (base['rec']-base['clear']*empty['rec']).norm(dim=0)
            for tag, c in (('own', cut), ('fixed', FIXED), ('low', .1)):
                held = base['sure'][Rt] >= c
                row.update({f'{tag}/held': int(held.sum()), f'{tag}/bg': int((held & (empty['sure'][Rt] >= c)).sum()),
                            f'{tag}/slots': int((alone[Rt] >= c).sum())})
            if part == 'gripper' or f['task'] != 'box':
                rest = ~np.isin(f['v'], R)
                c = xyz(R)+d
                keep = ((c >= 0) & (c < 64)).all(1)
                colors = f['color'][~rest]
                moved = volume(np.r_[f['v'][rest], flat(c[keep])], np.r_[f['color'][rest], colors[np.argsort(np.argsort(R))][keep]])
                erased = volume(f['v'][rest], f['color'][rest])
                kp = f['meta']['kmeans_kp']
                pts = (kp.reshape(64, 3).cpu().numpy()+1)*31.5
                hop = torch.as_tensor(tree.query(pts)[0] <= NEAR, device='cuda')
                kp = torch.where(hop[:, None], kp.reshape(64, 3)+torch.as_tensor(d/31.5, device='cuda', dtype=kp.dtype), kp.reshape(64, 3)).view_as(kp)
                old = R[(empty['sure'][Rt] >= FIXED).cpu().numpy()]
                goal = np.zeros(64**3, bool)
                goal[flat(xyz(old)[((xyz(old)+d >= 0) & (xyz(old)+d < 64)).all(1)]+d)] = True
                leave = torch.as_tensor(old[~goal[old]], device='cuda')
                free = torch.as_tensor(np.flatnonzero(goal & ~(empty['sure'] >= FIXED).cpu().numpy()), device='cuda')
                row.update(leave=len(leave), free=len(free))
                for edit_name, x2, meta in (('moved', moved, dict(f['meta'], kmeans_kp=kp)), ('erased', erased, f['meta'])):
                    _, first2, second2, _ = encode(x2, meta)
                    for which, latent in (('encoder', first2+second), ('transformer', first+second2), ('both', first2+second2)):
                        s = decode(p, on=off, bg=latent)['sure'] >= FIXED
                        row[f'{edit_name}/{which}/stay'] = int(s[leave].sum())
                        row[f'{edit_name}/{which}/arrive'] = int(s[free].sum())
            share = base['each'][:, Rt].sum(1).cpu().numpy()
            if near.any() and part == 'gripper':  # Edit the single nearby particle that draws most of the object.
                k = int(np.where(near, share, -1).argmax())
                one = torch.arange(24, device='cuda') == k
                size = lambda s: torch.where(one[:, None], torch.logit((scale.sigmoid()*s).clamp(1e-4, 1-1e-4)), scale)
                other = int(np.where(on.cpu().numpy() & ~near, base['each'].sum(1).cpu().numpy(), -1).argmax())
                swap = feat.clone()
                swap[k] = feat[other]
                hit = base['sure'] >= FIXED
                own = hit & (base['each'].argmax(0) == k) & (base['each'].max(0).values > base['clear']*empty['sure'])
                row['one/own'] = int(own.sum())
                for tag, s, kw in (('presence 0', 1, dict(on=gate*~one)), ('size 0.5', .5, dict(scale=size(.5))),
                                   ('size 1.5', 1.5, dict(scale=size(1.5))), ('look swap', 1, dict(features=swap))):
                    q = decode(p, **kw)
                    after = q['sure'] >= FIXED
                    changed = (after != hit) | (after & hit & ((q['rec']-base['rec']).abs().amax(0) > .1))
                    box = torch.as_tensor((np.abs(grid-centers[k][:, None]) <= max(s, 1)*half[k][:, None]+1).all(0), device='cuda')
                    mine = after & (q['each'].argmax(0) == k) & (q['each'].max(0).values > q['clear']*empty['sure'])
                    row.update({f'one/{tag}/changed': int(changed.sum()), f'one/{tag}/outside': int((changed & ~box).sum()),
                                f'one/{tag}/gone': int((own & ~after).sum()), f'one/{tag}/own': int(mine.sum())})
            rows.append(row)
        if f['example']:
            scenes.append((f, p, base, empty, pasted, z, scale, feat, gate, decode))
    spread = torch.cat(feats)
    spread = dict(mean=spread.mean(0).tolist(), std=spread.std(0).tolist())
    if demo_only:  # The latent spread needs all frames, so take it from the full run.
        return export(name, loss, cut, net, json.loads((out/f'{name}.json').read_text())['look'], scenes)
    m.write_json(out/f'{name}.json', dict(model=name, path=str(path), cut=cut, fixed=FIXED, job=m.job, source=source_record(net), rows=rows, look=spread))
    total = lambda g, k: sum(r.get(k, 0) for r in g)
    for part, task in (('gripper', 'box'), ('lifted', None)):
        g = [r for r in rows if r['index'] < 200 and r['part'] == part and task in (None, r['task'])]
        h = [r for r in g if 'leave' in r]
        s = {k: total(g, k)/total(g, 'n') for k in ('hidden_now', 'in_boxes')}
        for tag in ('own', 'fixed', 'low'):
            s.update({f'{tag}/found': total(g, f'{tag}/held')/total(g, 'n'), f'{tag}/bg': total(g, f'{tag}/bg')/max(1, total(g, f'{tag}/held')),
                      f'{tag}/slots_alone': total(g, f'{tag}/slots')/total(g, 'n')})
        s.update({k: total(h, k)/max(1, total(h, 'leave' if k.endswith('stay') else 'free')) for k in h[0] if k.startswith(('moved/', 'erased/'))} if h else {})
        o = [r for r in g if r.get('one/own')]
        s.update({k: total(o, k)/max(1, total(o, k.rsplit('/', 1)[0]+'/changed' if k.endswith('outside') else 'one/own'))
                  for k in (o[0] if o else {}) if k.startswith('one/') and k != 'one/own' and not k.endswith('changed')})
        print(name, part, json.dumps({k: round(v, 3) for k, v in s.items()}), flush=True)
    export(name, loss, cut, net, spread, scenes)


def export(name, loss, cut, net, spread, scenes):
    weights = {k: dict(shape=list(v.shape), data=b64(v.float().cpu().numpy())) for k, v in net.decoder_module.particle_dec.state_dict().items()}
    (web/'data'/f'{name}_decoder.json').write_text(json.dumps(dict(model=name, loss=loss, cut=cut, look=spread, weights=weights)))
    for f, p, base, empty, pasted, z, scale, feat, gate, decode in scenes:
        part = 'gripper' if 'gripper' in f['objects'] else 'lifted'
        R = f['objects'][part]
        d = direction(R, f['v'])
        centers = ((z+1)*32-.5).cpu().numpy()
        near = np.flatnonzero((gate > ON).cpu().numpy() & (cKDTree(xyz(R)).query(centers)[0] <= NEAR))
        bg = np.concatenate([empty['sure'][None].cpu().numpy() if loss == 'voxel' else np.zeros((1, 64**3), np.float32), empty['rec'].cpu().numpy()])
        spans = np.diff(np.asarray(f['bounds']), axis=0)[0]
        scene = dict(model=name, task=f['task'], episode=int(f['ep']), frame=int(f['t']), part=part, z=z.tolist(), size=scale.sigmoid().tolist(),
                     look=feat.tolist(), gate=gate.tolist(), near=near.tolist(), move=d.tolist(), aspect=(spans/spans.max()).tolist(),
                     background=b64(np.uint16(np.round(bg.clip(0, 1)*65535))), voxels=b64(f['v'].astype(np.int32)),
                     colors=b64(np.uint8(np.round(f['color'].clip(0, 1)*255))), object=b64(np.asarray(R, np.int32)))
        (web/'data'/f'{name}_{f["task"]}.json').write_text(json.dumps(scene))
        # A compound edit to check the browser code against, using the same rounded background.
        k = int(near[0]) if len(near) else 0
        z2, s2, l2, g2 = z.clone(), scale.sigmoid().clone(), feat.clone(), gate.clone()
        z2[k] += torch.tensor([5, -3, 2.5], device='cuda')/32
        s2[k] *= 1.4
        l2[k] += .7*torch.tensor(spread['std'], device='cuda')
        g2[(k+1) % 24] *= .35
        q = decode(p, z=z2, scale=torch.logit(s2.clamp(1e-4, 1-1e-4)), features=l2, on=g2)
        np.savez(out/f'check_{name}_{f["task"]}.npz', base=base['rec'].cpu(), base_sure=base['sure'].cpu(), rec=q['rec'].cpu(), sure=q['sure'].cpu(), patch=pasted)
        (out/f'check_{name}_{f["task"]}.json').write_text(json.dumps(dict(z=z2.tolist(), size=s2.tolist(), look=l2.tolist(), gate=g2.tolist(),
            base=b64(base['rec'].cpu().numpy()), base_sure=b64(base['sure'].cpu().numpy()), rec=b64(q['rec'].cpu().numpy()), sure=b64(q['sure'].cpu().numpy()))))


for name in names:
    study(name)
