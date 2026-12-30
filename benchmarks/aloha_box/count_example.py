"""Count forward multiplications for one recorded frame and the two trained DLP models."""
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from train import CachedBox, ROOT


class MultiplyCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.native_sparse_depth = 0
        self.matmul = Counter()
        self.elementwise = Counter()
        self.conv = Counter()
        self.conv_calls = Counter()
        self.seen = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        op = func._schema.name.split('::')[-1]
        self.seen[op] += 1
        if self.native_sparse_depth:
            return out
        if op in ('mm', 'bmm', 'addmm', 'baddbmm', '_addmm_activation'):
            self.matmul[op] += out.numel() * args[-2].shape[-1]
        elif op in ('linear', 'matmul'):
            self.matmul[op] += out.numel() * args[0].shape[-1]
        elif op == 'mv':
            self.matmul[op] += args[0].numel()
        elif op == 'dot':
            self.matmul[op] += args[0].numel()
        elif op.startswith('_scaled_dot_product'):
            q, k, v = args[:3]
            self.matmul[op] += math.prod(q.shape[:-2]) * q.shape[-2] * k.shape[-2] * (q.shape[-1] + v.shape[-1])
        elif op in ('mul', 'mul_') and isinstance(out, torch.Tensor) and out.is_floating_point():
            self.elementwise[op] += out.numel()
        elif op in ('square', 'square_') or (op in ('pow', 'pow_') and len(args) > 1 and isinstance(args[1], (int, float)) and args[1] == 2):
            if out.is_floating_point():
                self.elementwise[op] += out.numel()
        return out

    def install_hooks(self, model):
        import spconv.pytorch as spconv
        from modules.vision_modules import _SparsePointwiseConv

        normal_conv = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
        transpose_conv = (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)
        sparse_conv = (spconv.SubMConv3d, spconv.SparseConv3d)

        def sparse_pre(_layer, _inputs):
            self.native_sparse_depth += 1

        def count_layer(name, layer, inputs, out):
            x = inputs[0]
            if isinstance(layer, normal_conv):
                multiplies = out.numel() * layer.weight[0].numel()
            elif isinstance(layer, transpose_conv):
                multiplies = x.numel() * layer.weight[0].numel()
            else:
                self.native_sparse_depth -= 1
                if isinstance(layer, _SparsePointwiseConv):
                    multiplies = out.features.shape[0] * layer.weight.numel()
                else:
                    multiplies = sparse_pairs(layer, x, out) * layer.in_channels * layer.out_channels
            self.conv[name] += multiplies
            self.conv_calls[name] += 1

        handles = []
        for name, layer in model.named_modules():
            if isinstance(layer, (*sparse_conv, _SparsePointwiseConv)):
                handles.append(layer.register_forward_pre_hook(sparse_pre))
            if isinstance(layer, (*normal_conv, *transpose_conv, *sparse_conv, _SparsePointwiseConv)):
                handles.append(layer.register_forward_hook(lambda m, x, y, name=name: count_layer(name, m, x, y)))
        return handles


def sparse_pairs(layer, x, out):
    """Count the input/output coordinate pairs for every kernel offset."""
    source = x.indices.detach().cpu().numpy()
    target = out.indices.detach().cpu().numpy()
    active = np.zeros((x.batch_size, *x.spatial_shape), dtype=bool)
    active[tuple(source.T)] = True
    kernel = np.asarray(layer.kernel_size)
    dilation = np.asarray(layer.dilation)
    pad = kernel // 2 * dilation if layer.subm else np.asarray(layer.padding)
    origin = target[:, 1:] * np.asarray(layer.stride) - pad
    shape = np.asarray(x.spatial_shape)
    count = 0
    for offset in itertools.product(*(range(k) for k in kernel)):
        coords = origin + dilation * offset
        keep = np.all((coords >= 0) & (coords < shape), axis=1)
        count += int(np.count_nonzero(active[(target[keep, 0], *coords[keep].T)]))
    return count


def count_model(backend, run, x, mask, config):
    from modules import modules as dlp_modules
    from modules.vision_modules import Encoder as SparseEncoder
    from modules.vision_modules_dense import Encoder as DenseEncoder
    from voxel_models import DLP

    previous = dlp_modules.Encoder
    dlp_modules.Encoder = SparseEncoder if backend == 'sparse' else DenseEncoder
    try:
        model = DLP(**config['model'])
    finally:
        dlp_modules.Encoder = previous
    initial_parameter_count = sum(p.numel() for p in model.parameters())
    saved = torch.load(run / 'last.pt', map_location='cpu', weights_only=True, mmap=True)
    state = saved['model']
    projection_key = 'decoder_module.particle_dec.cnn_out_proj.weight'
    if projection_key in state:
        decoder = model.decoder_module.particle_dec
        weight = state[projection_key]
        decoder.cnn_out_proj = nn.Conv3d(weight.shape[1], weight.shape[0], weight.shape[2:])
        decoder._cnn_out_proj_inited = True
    model.load_state_dict(state, strict=True)
    model.to(x.device).eval()
    counter = MultiplyCounter()
    handles = counter.install_hooks(model)
    torch.manual_seed(config['seed'])
    with torch.no_grad(), counter:
        out = model(x, deterministic=True, warmup=False, with_loss=False)
    for handle in handles:
        handle.remove()
    torch.cuda.synchronize()
    assert counter.native_sparse_depth == 0 and counter.conv and counter.matmul, (
        counter.native_sparse_depth, len(counter.conv), counter.matmul, counter.seen.most_common(20))
    error = (out['rec'] - x).square()
    result = {
        'checkpoint': str(run / 'last.pt'),
        'initial_model_parameters': initial_parameter_count,
        'checkpoint_model_parameters': sum(p.numel() for p in model.parameters()),
        'encoder_convolution_multiplications': sum(v for n, v in counter.conv.items() if n.startswith('encoder_module.')),
        'decoder_convolution_multiplications': sum(v for n, v in counter.conv.items() if n.startswith('decoder_module.')),
        'all_convolution_multiplications': sum(counter.conv.values()),
        'matrix_multiplications_scalar_products': sum(counter.matmul.values()),
        'explicit_elementwise_multiplications_and_squares': sum(counter.elementwise.values()),
        'convolution_and_matrix_multiplications': sum(counter.conv.values()) + sum(counter.matmul.values()),
        'all_counted_multiplications': sum(counter.conv.values()) + sum(counter.matmul.values()) + sum(counter.elementwise.values()),
        'per_convolution': dict(counter.conv), 'convolution_calls': dict(counter.conv_calls),
        'matrix_ops': dict(counter.matmul), 'explicit_elementwise_ops': dict(counter.elementwise),
        'observed_ops': dict(counter.seen),
        'example_mse_all_voxels': float(error.mean()),
        'example_mse_occupied_voxels': float(error[mask.unsqueeze(1).expand_as(error)].mean()),
    }
    print(backend, {k: v for k, v in result.items() if not isinstance(v, dict)}, flush=True)
    return result


if __name__ == '__main__':
    import os
    import socket

    assert os.environ.get('SLURM_JOB_ID') and socket.gethostname().split('.')[0] != 'grogu'
    assert torch.cuda.device_count() == 1
    device = torch.device('cuda:0')
    torch.ones(1, device=device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    config = json.loads((ROOT / 'benchmarks/aloha_box/config.json').read_text())
    cache = ROOT / config['voxel_cache']
    manifest = json.loads((cache / 'manifest.json').read_text())
    index = manifest['splits']['val']['frames'].index([3, 0])
    x, mask, _ = CachedBox(cache, 'val', manifest)[index]
    runs = ROOT / 'runs/aloha_box'
    results = {}
    for backend, job in (('dense', 4227621), ('sparse', 4226541)):
        results[backend] = count_model(backend, runs / f'{backend}_{job}', x.unsqueeze(0).to(device),
                                       mask.unsqueeze(0).to(device), config)
        torch.cuda.empty_cache()
    artifact = ROOT / 'logs/box_vc_example_multiplications.json'
    artifact.write_text(json.dumps(dict(episode=3, frame=0, input_shape=list(x.shape),
        inference='single deterministic forward, loss disabled', gpu=torch.cuda.get_device_name(),
        slurm_job=os.environ['SLURM_JOB_ID'], **results), indent=2) + '\n')
    print(artifact, flush=True)
