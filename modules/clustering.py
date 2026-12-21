"""Independent Faiss E-means fits using the proposal prior's initial centers."""
import numpy as np
import torch


@torch.no_grad()
def emeans(points, initial, passes):
    from faiss.contrib.e_means import NumpyEmeans

    samples = points.float().cpu().numpy()
    starts = initial.float().cpu().numpy()
    centers = np.empty_like(starts)
    for i, scene in enumerate(samples):
        solver = NumpyEmeans(scene.shape[1], starts.shape[1], nepochs=passes,
                              seed=(torch.initial_seed() + i) % 2**32,
                              capture_assignments=False)
        centers[i], _ = solver.train(scene, init_centroids=starts[i].copy())
    if not np.isfinite(centers).all():
        raise FloatingPointError('Non-finite E-means centers')
    return torch.as_tensor(centers, device=points.device, dtype=points.dtype)
