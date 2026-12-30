"""Where does a dynamics update spend its time? Data loading, or the network at each precision and width."""
import sys
import time
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[2]/'3d-world-simulator'
sys.path[:0] = [str(root/'scripts'), str(root)]
from datasets.latent_seq import LatentSeqDataset
from models.dynamics_coarse3d import CoarseDynamics3D
torch.backends.cudnn.benchmark = True
ds = LatentSeqDataset('runs/world_sim/speed/latents', 13)
t = time.time()
items = [ds[i] for i in range(0, 80, 10)]
print(f'{torch.cuda.get_device_name()}: loading one sample {1000*(time.time()-t)/8:.0f} ms (one worker), a batch of 4 with 6 workers about {1000*(time.time()-t)/8*4/6:.0f} ms')
z = torch.stack([s['z_seq'] for s in items[:4]]).cuda()
act = torch.stack([s['actions'] for s in items[:4]]).cuda()
for width in (56, 32):
    for kind in ('fp32', 'fp16', 'bf16'):
        net = CoarseDynamics3D(latent_channels=8, action_dim=14, n_history=8, n_future=1, width=width, action_emb_dim=128, n_levels=3, film=True).cuda().train()
        opt = torch.optim.AdamW(net.parameters(), lr=8e-5)
        scale = torch.amp.GradScaler('cuda', enabled=kind == 'fp16')
        torch.cuda.reset_peak_memory_stats()
        for i in range(13):
            if i == 5:
                torch.cuda.synchronize()
                t = time.time()
            with torch.autocast('cuda', dtype=torch.float16 if kind == 'fp16' else torch.bfloat16, enabled=kind != 'fp32'):
                out = net(z[:, :9], act[:, :9].permute(1, 0, 2), noise_std=torch.ones(4, 9, device='cuda')*.1)[:, -1:]
            loss = (out.float()-z[:, 8:9]).square().mean()
            scale.scale(loss).backward()
            scale.step(opt)
            scale.update()
            opt.zero_grad()
        torch.cuda.synchronize()
        print(f'width {width} {kind}: {1000*(time.time()-t)/8:.0f} ms per prediction step (forward and backward, batch 4), {torch.cuda.max_memory_allocated()/2**30:.1f} GiB, {sum(q.numel() for q in net.parameters())/1e6:.1f}M parameters, loss {float(loss):.4f}', flush=True)
        del net, opt
