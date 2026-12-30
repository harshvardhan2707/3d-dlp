"""Runtime replacements for slow blocks. Frozen source files are not edited."""
import sys

import torch


def axis_weights(position, scale, n_in, n_out):
    """Trilinear border sampling along one axis as a matrix [B, n_out, n_in]."""
    grid = (torch.arange(n_out, device=position.device, dtype=position.dtype)*2+1)/n_out-1
    eps = 1e-9
    where = grid[None]*(1/(scale+eps))[:, None]-(position/(scale+eps))[:, None]
    u = (((where+1)*n_in-1)/2).clamp(0, n_in-1)
    low = u.detach().floor().clamp(max=n_in-2).long()
    frac = u-low
    weights = u.new_zeros(len(u), n_out, n_in)
    return weights.scatter(2, low[..., None], (1-frac)[..., None]).scatter(2, low[..., None]+1, frac[..., None])


def separable_paste(net):
    """Boxes are only shifted and scaled, so the 3D paste is three 1D interpolations."""
    module = sys.modules[type(net.decoder_module).__module__]
    original = module.spatial_transform

    def paste(image, z_pos, z_scale, out_dims, inverse=False, eps=1e-9, padding_mode='zeros'):
        if not inverse or padding_mode != 'border':
            return original(image, z_pos, z_scale, out_dims, inverse=inverse, eps=eps, padding_mode=padding_mode)
        with torch.autocast('cuda', enabled=False):
            image, z_pos, z_scale = image.float(), z_pos.float(), z_scale.float()
            n, c, d, h, w = image.shape
            D, H, W = out_dims[-3:]
            ax, ay, az = [axis_weights(z_pos[:, i], z_scale[:, i], a, b) for i, (a, b) in enumerate(((w, W), (h, H), (d, D)))]
            y = torch.bmm(image.reshape(n, c*d*h, w), ax.transpose(1, 2)).view(n, c*d, h, W)
            y = torch.matmul(ay[:, None], y).view(n, c, d, H*W)
            return torch.matmul(az[:, None], y).view(n, c, D, H, W)
    module.spatial_transform = paste


def kmeans(net, variant):
    """stock | fastinit[-ITERS]. fastinit draws k-means++ seeds by inverse CDF, without a GPU sync per seed."""
    if variant == 'stock':
        return
    if variant == 'cpu':  # The cached Push Buttons test bank was generated on a CPU.
        import copy
        torch.set_num_threads(2)
        prior = copy.deepcopy(net.prior_module).cpu()
        net.prior_module.encode_prior = lambda x, **k: tuple(t.cuda() for t in prior.encode_prior(x.cpu()))
        return
    km = net.prior_module.rgb_km
    iters = int(variant.split('-')[1]) if '-' in variant else km.iters

    def init(X, K):
        B, N, D = X.shape
        C = X.new_empty(B, K, D)
        rows = torch.arange(B, device=X.device)
        C[:, 0] = X[rows, torch.randint(0, N, (B,), device=X.device)]
        best = X.new_full((B, N), float('inf'))
        draws = torch.rand(K, B, 1, device=X.device, dtype=torch.float64)
        for j in range(1, K):
            best = torch.minimum(best, (X-C[:, j-1:j]).square().sum(-1))
            cdf = best.double().cumsum(1)
            pick = torch.searchsorted(cdf, draws[j]*cdf[:, -1:], right=True).clamp(max=N-1)
            C[:, j] = X[rows, pick[:, 0]]
        return C

    def lloyd(X, K, iters=iters, tol=None):
        B, N, D = X.shape
        C = init(X, K)
        ones = X.new_ones(B, N, 1)
        for _ in range(iters_used):
            A = torch.cdist(X, C).argmin(2, keepdim=True)
            total = torch.zeros_like(C).scatter_add_(1, A.expand(-1, -1, D), X)
            count = X.new_zeros(B, K, 1).scatter_add_(1, A, ones)
            C = torch.where(count > 0, total/count.clamp_min(1), C)
        return C, None  # The caller reassigns every kept voxel and ignores this assignment.
    iters_used = iters
    km._batched_kmeans = lambda X, K, iters=None, tol=None: lloyd(X, K)


def gpu_batches(ds):
    """Send only the occupied voxels to the GPU and fill the grids there. Same tensors as ds.batch."""
    import numpy as np
    original = ds.batch

    def batch(ids, device):
        rows = [ds.rows[i] for i in ids]
        voxel = torch.from_numpy(np.concatenate([np.asarray(v, dtype=np.int64)+j*64**3 for j, (v, _) in enumerate(rows)])).to(device)
        color = torch.from_numpy(np.concatenate([np.asarray(c, dtype=np.float32) for _, c in rows])).to(device)
        x = torch.zeros(len(rows)*64**3, 3, device=device)
        x[voxel] = color
        mask = torch.zeros(len(rows)*64**3, dtype=torch.bool, device=device)
        mask[voxel] = True
        x = x.view(len(rows), 64**3, 3).transpose(1, 2).reshape(len(rows), 3, 64, 64, 64)
        return x, mask.view(len(rows), 64, 64, 64), {k: v[ids].to(device) for k, v in ds.prior.items()}
    ids = [0, 1500, 2500, 3999]
    (x, mask, meta), (x1, mask1, meta1) = original(ids, 'cuda'), batch(ids, 'cuda')
    assert torch.equal(x, x1) and torch.equal(mask, mask1) and all(torch.equal(meta[k], meta1[k]) for k in meta)
    ds.batch = batch
