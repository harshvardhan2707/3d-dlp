"""Before training: old models still give the same pictures, and the two new switches do what they claim."""
import sys
sys.argv = sys.argv[:1]
import edit
edit.data = [f for f in edit.data if f['example']]
import numpy as np
import torch
from edit import m, root, volume
from losses import above_table, box_cover, hide_above_table, slot_weights, split_occupancy, voxel_loss
from utils.util_func import spatial_transform

z, size = torch.rand(200, 3, device='cuda')*2.2-1.1, torch.rand(200, 3, device='cuda')*.9+.02
want = spatial_transform(z.new_ones(200, 1, 8, 8, 8), z, size, (200, 1, 64, 64, 64), inverse=True, padding_mode='zeros')
gap = float((want-box_cover(z, size, 8, 64)).abs().max())
print('box mask against the original paste: largest gap', gap, flush=True)
assert gap < 1e-3


def fill(net, path):
    f = edit.data[0]
    with torch.no_grad():
        net(volume(f['v'], f['color']), meta=f['meta'], deterministic=True)
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['model'], strict=True)


for name in ('voxel_learned', 'table', 'table_bounded'):
    net, now, path, _, _ = edit.load(name)
    seen, dec = {}, net.decoder_module
    inner, bg = dec.composite_rgb, dec.bg_dec.forward

    def keep_old(a, rgb, on, *k):
        seen.update(rgb=rgb, slot=now['slot_occ'])
        return inner(a, rgb, on, *k)

    def back_old(*a, **k):
        seen['bg'] = bg(*a, **k)
        return seen['bg']
    dec.composite_rgb, dec.bg_dec.forward = keep_old, back_old
    fill(net, path)
    for f in edit.data:
        torch.manual_seed(42)
        with torch.no_grad():
            p = net(volume(f['v'], f['color']), meta=f['meta'], deterministic=True)
        a, clear = p['alpha_masks'].view(1, 24, 1, 64, 64, 64), p['bg_mask']  # The old formula, by hand, in the same pass.
        w = a/(a.sum(1, keepdim=True)+1e-6)
        same = max(float(((w*seen['rgb']).sum(1)+clear*seen['bg']-p['rec_rgb']).abs().max()), float(((w*seen['slot']).sum(1)+clear*now['bg_occ']-now['occ']).abs().max()))
        with np.load(path.parent/f"{f['task']}.npz") as old:
            c = np.abs(p['rec_rgb'][0].float().cpu().numpy()-old['rec'])
            o, new = old['sure'], now['occ'][0, 0].float().cpu().numpy()
        flips, drawn = int(((o >= .25) != (new >= .25)).sum()), int((o >= .25).sum())
        print(name, f['task'], 'old formula, same pass: %.1e | saved picture: color mean %.1e max %.4f, occupancy max %.4f, flips %d of %d' % (same, c.mean(), c.max(), np.abs(o-new).max(), flips, drawn), flush=True)
        assert same < 1e-5 and c.mean() < 1e-3 and flips < .01*drawn  # Saved on other GPUs, so only a sanity limit.

for block in (False, True):
    net = m.build('cuda')
    now = split_occupancy(net, bounded=True, honest=True, block=block)
    hide_above_table(net, now)
    seen = {}
    dec = net.decoder_module
    inner, bg = dec.composite_rgb, dec.bg_dec.forward

    def keep(a, rgb, on, *k):
        seen.update(rgb=rgb, slot=now['slot_occ'])
        return inner(a, rgb, on, *k)

    def back(*a, **k):
        seen['bg'] = bg(*a, **k)
        return seen['bg']
    dec.composite_rgb, dec.bg_dec.forward = keep, back
    fill(net.eval(), root/'runs/particle_opacity4k/screen/table_bounded/last.pt')
    for f in edit.data:
        x = volume(f['v'], f['color'])
        net.zero_grad()
        torch.manual_seed(42)
        p = net(x, meta=f['meta'], deterministic=True)
        a, gate = p['alpha_masks'].view(1, 24, 1, 64, 64, 64), p['obj_on']
        w, clear = slot_weights(a, True), p['bg_mask']
        assert float((w.sum(1)+clear-1).abs().max()) < 1e-5  # Slots and background always share exactly one whole.
        assert float(((w*seen['rgb']).sum(1)+clear*seen['bg']-p['rec_rgb']).abs().max()) < 1e-5
        assert float(((w*seen['slot']).sum(1)+clear*now['bg_occ']-now['occ']).abs().max()) < 1e-5
        up = above_table(x)
        top = float((now['bg_occ']*up).max()), float((seen['bg']*up).max())
        assert (max(top) == 0) == block, top
        gate.retain_grad()
        voxel_loss(now['occ'], p['rec_rgb'].float(), x, (x.abs().sum(1, keepdim=True) > 0).float()).backward()
        assert gate.grad.abs().sum() > 0
        with torch.no_grad():  # Half the presence must halve what slots draw wherever they do not already fill the voxel.
            before = now['occ']-clear*now['bg_occ']
            net.decode_all(p['z'], p['z_scale'], p['z_features'], gate*.5, p['z_depth'], p['z_bg_features'], p['z_context'])
            free = a.sum(1) < 1
            half = now['occ']-(1-(a.sum(1)*.5).clamp(max=1))*now['bg_occ']
            assert float(((half-before*.5)*free).abs().max()) < 1e-5
        print('block', block, f['task'], 'background peak above table: occupancy %.3f color %.3f' % top, 'ok', flush=True)
print('ALL OK')
