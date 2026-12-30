"""Before training: the background encoder is blind above the table, and the penalty reaches only what it should."""
import numpy as np
import torch

from shared import presence, root
run = presence('dense', 'learned', 'aloha')
m = run.m
from losses import above_table, hide_above_table, split_occupancy, table_loss
ds = run.dataset()
for bounded in (False, True):
    net = m.build('cuda')
    net.load_state_dict(torch.load(run.base/'initial.pt', weights_only=True, map_location='cpu'), strict=True)
    now = split_occupancy(net, bounded=bounded)
    hide_above_table(net)
    seen = {}
    net.encoder_module.bg_encoder.register_forward_hook(lambda mod, a, o: seen.update(x=a[0].detach()))
    net.eval()
    ids = [0, 1000, 2000, 3000]
    x, mask, meta = ds.batch(ids, 'cuda')
    up = above_table(x)
    for j, i in enumerate(ids):  # Same rule as the edit test, written independently there.
        v = np.asarray(ds.rows[i][0]).astype(np.int64)
        level = v//4096
        lifted = v[level > np.bincount(level).argmax()+3]
        mine = np.flatnonzero((up[j, 0] & mask[j]).reshape(-1).cpu().numpy())
        assert np.array_equal(np.sort(lifted), mine), (i, len(lifted), len(mine))
        print(ds.keys[i], 'above table', len(lifted), 'of', len(v), flush=True)
    p = net(x, meta=meta, deterministic=True)
    assert (seen['x']*up).abs().sum() == 0 and torch.equal(seen['x']*~up, x*~up)
    loss = table_loss(now, x)
    loss.backward()
    g = {k: float(sum(q.grad.abs().sum() for q in part.parameters() if q.grad is not None)) for k, part in
         (('background decoder', net.decoder_module.bg_dec), ('particle decoder', net.decoder_module.particle_dec))}
    assert g['background decoder'] > 0 and g['particle decoder'] == 0, g
    if bounded:  # No opacity may remain outside a slot's box.
        z, half = p['z'].reshape(4, 24, 3), p['z_scale'].reshape(4, 24, 3).sigmoid()
        line = (torch.arange(64, device='cuda')+.5)/32-1
        zz, yy, xx = torch.meshgrid(line, line, line, indexing='ij')
        out = ((torch.stack((xx, yy, zz), -1)-z[:, :, None, None, None]).abs() > (half*1.13)[:, :, None, None, None]).any(-1)
        assert float((p['alpha_masks'].reshape(4, 24, 64, 64, 64)*out).max()) == 0
    print('bounded', bounded, 'penalty', float(loss)/4/64, g, 'ok', flush=True)
