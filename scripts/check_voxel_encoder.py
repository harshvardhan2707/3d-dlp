"""Check spconv weight conversion, spatial alignment, gradients and scene metrics."""
import torch
from torch.nn import functional as F

from train import DenseEncoder as Dense, SparseEncoder as Sparse
from eval.eval_vox import compute_masked_color_psnr, compute_occupancy_iou


def check_encoder():
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    args = dict(ch=32, ch_mult=(1, 2), num_res_blocks=1, residual=False,
                attn_resolutions=[], in_channels=3, resolution=8, z_channels=8,
                mid_blocks=False, double_z=False)
    dense, sparse = Dense(**args).cuda(), Sparse(**args).cuda()
    sparse.load_state_dict(dense.state_dict(), strict=True)
    x = torch.rand(2, 3, 8, 10, 12, device='cuda', requires_grad=True)
    # A black surface must still participate when given explicit support.
    with torch.no_grad():
        x[0, :, 1, 3, 7] = 0
    assert not sparse(torch.zeros_like(x)).any()
    for full in (True, False):
        mask = torch.ones_like(x[:, :1], dtype=torch.bool)
        if not full:
            mask.zero_()
            mask[0, 0, 1, 3, 7] = True
            mask[0, 0, -1, -1, -1] = True
        active = mask[:, 0]
        # Dense oracle masks after each convolution, before GroupNorm, and
        # after activation. Stride-2 support follows the high-side padding.
        if full:
            expected = dense(x)
        else:
            h = dense.conv_in(x * mask) * mask
            for level in dense.down:
                block = level.block[0]
                h = F.gelu(block.norm(block.conv(h) * mask)) * mask
                if hasattr(level, 'downsample'):
                    mask = F.max_pool3d(F.pad(mask.float(), (0,1)*3), 3, 2).bool()
                    h = level.downsample(h) * mask
            expected = dense.conv_out(h) * mask
        actual = sparse(x, active_mask=active)
        probe = torch.randn_like(actual)
        a = torch.autograd.grad(actual, x, probe)[0]
        b = torch.autograd.grad(expected, x, probe)[0]
        print('full', full, 'max output and gradient errors',
              (actual-expected).abs().max().item(), (a-b).abs().max().item())
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)


def check_metrics():
    x = torch.zeros(2, 3, 2, 2, 2)
    x[0, :, 0] = 1
    x[1, :, 1] = 1
    y = x.clone()
    y[0] *= .5
    y[1] = y[1].flip(1)
    assert compute_occupancy_iou(x, y) == .5
    assert abs(compute_masked_color_psnr(x, y) - 3.0103) < 1e-4


if __name__ == '__main__':
    check_metrics()
    check_encoder()
    print('Passed')
