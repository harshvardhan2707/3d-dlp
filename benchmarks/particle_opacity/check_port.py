"""The fork's separate_occupancy option must match the recipe used in the short trainings.

usage: check_port.py tested FILE   (frozen source + losses.py, writes weights, batch, loss and gradients)
       check_port.py fork FILE     (3d-dlp, loads them and compares)
"""
import sys
from pathlib import Path

import torch

side, file = sys.argv[1:]
root = Path(__file__).resolve().parents[2]
weights = dict(beta_kl=.2, kl_balance=.005, beta_rec=1., beta_obj=.02)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False


def grads(net):
    return {k: p.grad.cpu() for k, p in net.named_parameters() if p.grad is not None}


if side == 'tested':
    from shared import presence
    run = presence('dense', 'learned', 'aloha')
    from fast import separable_paste
    from losses import split_occupancy, voxel_loss
    import voxel_models
    made, init = [], voxel_models.DLP.__init__

    def record(self, *args, **kwargs):
        assert not args
        made.append(kwargs)
        init(self, **kwargs)
    voxel_models.DLP.__init__ = record
    net = run.m.build('cuda')
    net.load_state_dict(torch.load(run.base/'initial.pt', weights_only=True, map_location='cpu'))
    separable_paste(net)
    now = split_occupancy(net)
    x, mask, meta = run.dataset().batch([0, 1200, 2400, 3600], 'cuda')
    with torch.no_grad():
        net.eval()(x, meta=meta, gt_occ_mask=mask)
    torch.manual_seed(7)
    p = net.train()(x, meta=meta, gt_occ_mask=mask, with_loss=True, **weights)
    parts = p['loss_dict']
    value = voxel_loss(now['occ'], p['rec_rgb'], x, mask[:, None].float())/len(x)/64 + .2*parts['kl'] + .02*parts['loss_obj_reg'] + 1e-3*parts['alpha_sparsity']
    value.backward()
    torch.save(dict(options=made[-1], state=net.state_dict(), x=x, mask=mask, meta=meta, loss=value.detach(), occ=now['occ'].detach(),
                    rec=p['rec_rgb'].detach(), grads=grads(net)), file)
    print('tested recipe loss', float(value))
else:
    sys.path.insert(0, str(root/'3d-dlp'))
    sys.path.append('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages')  # as in 3d-dlp/train.py
    from voxel_models import DLP
    import voxel_models
    assert Path(voxel_models.__file__).parent == root/'3d-dlp'
    from modules import modules as networks
    from modules.vision_modules_dense import Encoder
    networks.Encoder = Encoder  # the fork defaults to the sparse encoder
    d = torch.load(file, weights_only=False)
    net = DLP(**d['options'], separate_occupancy=True).cuda()
    bias = [float(m.cnn.conv_out.bias[-1]) for m in (net.decoder_module.particle_dec, net.decoder_module.bg_dec)]
    assert bias == [-3, -3], bias
    with torch.no_grad():
        net.eval()(d['x'], meta=d['meta'], gt_occ_mask=d['mask'])
    lazy = [k for k in net.state_dict() if 'cnn_out_proj' in k]  # created on first use, never applied
    print(net.load_state_dict({k: v for k, v in d['state'].items() if k not in lazy}, strict=False))
    torch.manual_seed(7)
    p = net.train()(d['x'], meta=d['meta'], gt_occ_mask=d['mask'], with_loss=True, **weights)
    p['loss_dict']['loss'].backward()
    mine = grads(net)
    assert mine.keys() == d['grads'].keys(), mine.keys() ^ d['grads'].keys()
    a, b = [torch.cat([g[k].flatten() for k in sorted(mine)]) for g in (mine, d['grads'])]
    gaps = dict(loss=abs(float(p['loss_dict']['loss']/d['loss'])-1), occ=float((p['occ']-d['occ']).norm()/d['occ'].norm()),
                rgb=float((p['rec_rgb']-d['rec']).norm()/d['rec'].norm()), gradient=float((a-b).norm()/b.norm()))
    print('fork loss', float(p['loss_dict']['loss']), 'relative gaps', gaps)
    assert max(gaps.values()) < 1e-3
    # The option must leave the default model alone.
    plain = DLP(**d['options'])
    assert plain.decoder_module.particle_dec.num_chans == 4 and plain.decoder_module.bg_dec.cdim == 3
    print('PASS')
