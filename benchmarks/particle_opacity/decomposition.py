"""Decomposition scores for one frame: do particles separate the objects, and does the background hold only the background?

Two ways to say who a voxel belongs to, both the same for every model:
owner   the background when bg_mask > .5, else the strongest particle (rule of the public 3D-DLP reproduction)
drawer  whoever contributes most to what is drawn there: blend weight times occupancy, or times brightness without an occupancy channel
"""
import numpy as np
import torch


def watch(net, now, honest=False):
    """Record what each slot and the background draw. Call after split_occupancy."""
    from losses import slot_weights
    dec = net.decoder_module
    blend, background = dec.composite_rgb, dec.bg_dec.forward

    def composite(a, rgb, on, *k):
        drawn = now['slot_occ'].clone() if 'slot_occ' in now else rgb.norm(dim=2, keepdim=True)
        out = blend(a, rgb, on, *k)
        now['by_slot'] = slot_weights(out[0], honest)*drawn
        return out

    def bg(*a, **k):
        out = background(*a, **k)
        now['by_bg'] = now['bg_occ'] if 'bg_occ' in now else out[:, :3].norm(dim=1, keepdim=True)
        return out
    dec.composite_rgb, dec.bg_dec.forward = composite, bg


def assign(p, now):
    """Two label grids [64^3]: 0 = background, k = particle k."""
    clear, alpha = p['bg_mask'].reshape(-1), p['alpha_masks']
    n = alpha.shape[-4] if alpha.shape[-4] != 1 else alpha.shape[-5]
    alpha = alpha.reshape(n, -1)
    drawn = torch.cat(((clear*now['by_bg'].reshape(-1))[None], now['by_slot'].reshape(n, -1)))
    return dict(owner=torch.where(clear > .5, 0, 1+alpha.argmax(0)), drawer=drawn.argmax(0))


def ari(a, b):
    """Adjusted Rand index of two integer labelings: 1 = same grouping, 0 = chance."""
    table = np.zeros((a.max()+1, b.max()+1))
    np.add.at(table, (a, b), 1)
    pairs = lambda n: (n*(n-1)/2).sum()
    x, y, both, total = pairs(table.sum(0)), pairs(table.sum(1)), pairs(table), len(a)*(len(a)-1)/2
    expected = x*y/total
    return float((both-expected)/((x+y)/2-expected)) if (x+y)/2 > expected else 1.


def scores(slot, labels, lifted):
    """slot: 0 = background, k = particle k. labels: -1 unknown, else object id. lifted: above the table. One entry per occupied voxel."""
    r = {}
    if lifted.any() and (~lifted).any():
        up, down = float((slot[lifted] > 0).mean()), float((slot[~lifted] == 0).mean())
        r.update(objects_by_particles=up, table_by_background=down, fg_bg_accuracy=(up+down)/2)
    known = labels >= 0
    ids = np.unique(labels[known])
    if len(ids) > 1:
        a, b = np.searchsorted(ids, labels[known]), slot[known]
        r['ari'] = ari(a, b)
        table = np.zeros((len(ids), b.max()+1))
        np.add.at(table, (a, b), 1)
        if table[:, 1:].sum():
            r['purity'] = float(table[:, 1:].max(0).sum()/table[:, 1:].sum())  # Particles' voxels that lie on the particle's main object.
        size = np.bincount(slot, minlength=table.shape[1])[:table.shape[1]]
        overlap = table/(table.sum(1, keepdims=True)+size[None]-table).clip(1)
        r['best_overlap'] = float(overlap[:, 1:].max(1).mean()) if table.shape[1] > 1 else 0.
    return r


if __name__ == '__main__':  # Known answers.
    o = np.array([0]*50+[1]*50)
    up = np.ones(100, bool)
    up[:10] = False
    assert ari(o, o) == 1 and abs(ari(o, np.random.default_rng(0).integers(0, 2, 100))) < .1
    s = scores(o+1, o, up)
    assert s['ari'] == 1 and s['purity'] == 1 and s['best_overlap'] == 1 and s['objects_by_particles'] == 1 and s['table_by_background'] == 0
    s = scores(np.zeros(100, int), o, up)
    assert s['ari'] == 0 and s['best_overlap'] == 0 and 'purity' not in s and s['fg_bg_accuracy'] == .5
    s = scores(np.ones(100, int), o, up)
    assert s['ari'] == 0 and s['purity'] == .5 and s['best_overlap'] == .5
    print('DECOMPOSITION OK')
