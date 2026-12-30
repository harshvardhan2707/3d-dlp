"""Occupancy/color split and the voxel, render and particle losses adapted from 3D World Simulator.

The released model predicts one RGB grid whose empty voxels are zero, so an uncertain surface is
fitted by a dark color. Here the slots and the background each gain an occupancy channel. RGB then
means color given that the voxel is occupied.
"""
import torch
import torch.nn.functional as F
from torch import nn

VIEWS = ((2, True), (3, False), (3, True), (4, False), (4, True))  # top, then the four sides


def widen(conv, bias):
    """Add one output channel, keeping the existing filters."""
    new = nn.Conv3d(conv.in_channels, conv.out_channels+1, conv.kernel_size, conv.stride, conv.padding,
                    padding_mode=conv.padding_mode).to(conv.weight)
    with torch.no_grad():
        nn.init.normal_(new.weight, 0, .005)
        new.weight[:-1] = conv.weight
        new.bias[:-1] = conv.bias
        new.bias[-1] = bias
    return new


def slot_weights(alpha, honest):
    """Each slot's weight in a voxel; alpha is [..., slots, ...] with slots in dimension 1.

    The released blend divides by the summed opacity, so a lone slot draws at full strength however low its presence.
    The honest blend divides only where the sum exceeds one, matching the background's 1-min(sum, 1).
    """
    total = alpha.sum(1, keepdim=True)
    return alpha/total.clamp(min=1) if honest else alpha/(total+1e-6)


def box_cover(z, size, cells, out):
    """One inside each box, fading to zero within half a patch cell outside. Equals pasting ones with zero padding. [n, 1, D, H, W]"""
    g = (torch.arange(out, device=z.device, dtype=z.dtype)*2+1)/out-1
    u = (((g[None, None]-z[..., None])/(size[..., None]+1e-9)+1)*cells-1)/2
    x, y, zz = torch.minimum(u+1, cells-u).clamp(0, 1).unbind(1)
    return (zz[:, :, None, None]*y[:, None, :, None]*x[:, None, None, :])[:, None]


def split_occupancy(net, bounded=False, honest=False, block=False):
    """Returns a dict that each forward pass fills with occ, the slot patches and their boxes.

    honest: presence fades a slot. block: the background cannot draw above the table (needs hide_above_table).
    """
    dec, now = net.decoder_module, dict(honest=honest)
    dec.particle_dec.cnn.conv_out = widen(dec.particle_dec.cnn.conv_out, -3.)
    dec.particle_dec.num_chans += 1
    dec.bg_dec.cnn.conv_out = widen(dec.bg_dec.cnn.conv_out, -3.)
    composite, background = dec.composite_rgb, dec.bg_dec.forward

    def decode(z_kp, z_features, z_scale=None, z_ctx=None, translation=None):
        b, n = z_kp.shape[:2]
        patches = dec.particle_dec(z_features, context=z_ctx)
        patches = patches.view(b, n, *patches.shape[1:]).float()
        grid = dec.translate_patches(z_kp, patches, z_scale, translation)
        alpha = grid[:, :, :1].sigmoid()
        if bounded:
            cover = box_cover(z_kp.reshape(-1, 3).float(), z_scale.sigmoid().reshape(-1, 3).float(), patches.shape[-1], grid.shape[-1])
            alpha = alpha*cover.view_as(alpha)
        now.update(patches=patches, slot_occ=grid[:, :, 4:5].sigmoid(), z=z_kp, scale=z_scale)
        return patches, alpha, grid[:, :, 1:4].sigmoid(), None

    def blend(a_obj, rgb_obj, obj_on, eps=1e-6):
        a, clear, rgb, depth = composite(a_obj, rgb_obj, obj_on, eps)
        w = slot_weights(a, honest)
        if honest:
            total = a.sum(1)
            rgb = rgb*(total+eps)/total.clamp(min=1)  # The released blend, times how much of the voxel the slots really cover.
        now.update(occ=(w*now.pop('slot_occ')).sum(1), clear=clear)
        return a, clear, rgb, depth

    def bg(*args, **kwargs):  # The decoder composites slots before it decodes the background.
        out = background(*args, **kwargs).float()
        if block:
            out = out*~now['up']
        now['bg_occ'] = out[:, 3:4]
        now['occ'] = now['occ'].float()+now.pop('clear').float()*out[:, 3:4]
        return out[:, :3]
    dec.decode_rgb_unified, dec.composite_rgb, dec.bg_dec.forward = decode, blend, bg
    return now


def above_table(x, margin=3):
    """True more than `margin` voxels above the fullest height level. Uses only the input, so it also works at test time."""
    count = (x.abs().sum(1) > 0).sum((2, 3))  # [B, z]
    z = torch.arange(x.shape[2], device=x.device)
    return (z[None] > count.argmax(1, keepdim=True)+margin)[:, None, :, None, None].expand(-1, 1, *x.shape[2:])


def hide_above_table(net, now=None, margin=3):
    """The background encoder no longer receives anything above the table. Particles still see everything."""
    def hide(module, args):
        up = above_table(args[0], margin)
        if now is not None:
            now['up'] = up
        return (args[0]*~up, *args[1:])
    net.encoder_module.bg_encoder.register_forward_pre_hook(hide)


def table_loss(now, x, margin=3):
    """The background must be empty above the table, whether or not a particle covers it there."""
    up = above_table(x, margin)
    return -(1-now['bg_occ'].float().clamp(1e-5, 1-1e-5)).log()[up].sum()


def project(occ, rgb):
    """Differentiable orthographic renders. Nearer voxels hide farther ones. Returns RGB and depth per view."""
    images, depths = [], []
    for dim, flip in VIEWS:
        o, c = (occ.flip(dim), rgb.flip(dim)) if flip else (occ, rgb)
        clear = (1-o).cumprod(dim)
        weight = o*torch.cat((torch.ones_like(clear.narrow(dim, 0, 1)), clear.narrow(dim, 0, o.shape[dim]-1)), dim)
        shape = [1]*5
        shape[dim] = -1
        t = (torch.arange(o.shape[dim], device=o.device, dtype=o.dtype)/o.shape[dim]).view(shape)
        images.append((weight*c).sum(dim))
        depths.append((weight*t).sum(dim)+clear.narrow(dim, o.shape[dim]-1, 1).squeeze(dim))
    return torch.stack(images, 1), torch.stack(depths, 1)


def voxel_loss(occ, rec, x, mask, lift=1., level=0):
    """Occupancy BCE everywhere, plus L1 color on occupied voxels only.

    lift: how many times an occupied voxel counts when it is more than `level` voxels above the table. Empty voxels count once.
    """
    if lift != 1:
        w = 1+(lift-1)*mask*above_table(x, level)
        return F.binary_cross_entropy(occ.clamp(1e-5, 1-1e-5), mask, weight=w, reduction='sum')+4*((rec-x).abs()*mask*w).sum()
    return F.binary_cross_entropy(occ.clamp(1e-5, 1-1e-5), mask, reduction='sum')+4*((rec-x).abs()*mask).sum()


def render_loss(occ, rec, x, mask):
    image, depth = project(occ.clamp(0, 1), rec)
    with torch.no_grad():
        want, far = project(mask, x)
    return 4*(image-want).abs().sum()+(depth-far).abs().sum()


def particle_loss(now, x, mask):
    """Each slot must reproduce the occupancy and color inside its own box, and be opaque there."""
    patches, z, scale = now['patches'], now['z'].detach().float(), now['scale'].detach().sigmoid().float()
    b, n, _, p = patches.shape[:4]
    line = (torch.arange(p, device=x.device)*2+1)/p-1
    zz, yy, xx = torch.meshgrid(line, line, line, indexing='ij')
    where = z[:, :, None, None, None]+scale[:, :, None, None, None]*torch.stack((xx, yy, zz), -1)
    with torch.no_grad():
        crop = F.grid_sample(torch.cat((x*mask, mask), 1), where.reshape(b, n*p, p, p, 3), align_corners=False)
        crop = crop.view(b, 4, n, p, p, p).transpose(1, 2)
        solid = crop[:, :, 3:].clamp(0, 1)
        color = crop[:, :, :3]/solid.clamp(min=1e-3)
    fit = sum(F.binary_cross_entropy_with_logits(patches[:, :, c:c+1], solid, reduction='sum') for c in (0, 4))
    return fit+4*((patches[:, :, 1:4].sigmoid()-color).abs()*solid).sum()
