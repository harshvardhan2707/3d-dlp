"""Model loading and the bounded-opacity patch shared by the particle-opacity experiments."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[2]


def presence(arm, condition, dataset):
    """Import the matched presence trainer, whose modules read their setup from argv."""
    sys.argv = [sys.argv[0], arm, condition, dataset]
    folder = root/'benchmarks/rlbench_presence'
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location('presence_training', folder/'train.py')
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    return run


def same_network(run):
    """Build the 8.35M-parameter ALOHA network whatever the data, and return its starting weights.

    The RLBench preset describes another network (23.1M parameters, a larger background branch, other anchors).
    """
    keep = {k: run.m.cfg[k] for k in ('tasks', 'num_epochs', 'precompute_kmeans', 'beta_obj')}
    cfg = json.loads((root/'runs/multitask3000_aloha_4269863/config.json').read_text())
    run.m.cfg.clear()
    run.m.cfg.update(cfg, **keep)
    return root/'runs/multitask_blend20k/aloha/initial.pt'


def source_record(net):
    record = {}
    for part in (net, net.decoder_module, net.encoder_module):
        file = Path(sys.modules[type(part).__module__].__file__).resolve()
        record[str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
    return record


def bound_opacity(net):
    """Fade each slot's opacity to zero across the edge of its own box.

    The decoder pastes opacity logits with border padding, so edge values repeat to the grid
    wall. Multiplying by a pasted patch of ones keeps the interior and stays differentiable in
    the box position and size. RGB, blending and loss are unchanged.
    """
    from utils.util_func import spatial_transform
    dec = net.decoder_module
    original = dec.decode_rgb_unified

    def decode(z_kp, z_features, z_scale=None, z_ctx=None, translation=None):
        patches, alpha, rgb, depth = original(z_kp, z_features, z_scale=z_scale, z_ctx=z_ctx, translation=translation)
        b, n = z_kp.shape[:2]
        ones = patches.new_ones(b*n, 1, *patches.shape[-3:])
        cover = spatial_transform(ones, z_kp.reshape(-1, 3), z_scale.sigmoid().reshape(-1, 3),
                                  (b*n, 1, *alpha.shape[-3:]), inverse=True, padding_mode='zeros')
        return patches, alpha*cover.view_as(alpha), rgb, depth
    dec.decode_rgb_unified = decode


def load(run, path, bounded=False, paper=False):
    net = run.m.build('cuda')
    ck = torch.load(path, weights_only=True, map_location='cpu')
    run.m.restore_projection(net, ck['model'], 'cuda')
    if run.condition == 'always':
        run.disable_presence(net)
    net.load_state_dict(ck['model'], strict=True)
    if bounded:
        bound_opacity(net)
    if paper:
        from compositing import use_paper_blend
        use_paper_blend(net)
    step = ck.get('step', 500*ck.get('epoch', 0))
    return net.eval(), step
