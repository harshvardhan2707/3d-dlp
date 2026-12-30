"""The simulator's own scripts/train_dynamics.py in fp16 with loss scaling, for GPUs that can only emulate bf16.

usage: train_small.py [train_dynamics.py options]
Four lines of the original are swapped as it is loaded; the file itself is not touched. On a Quadro RTX 6000
a prediction step takes 165 ms instead of 1104 ms (batch 4, profile_step.py).
"""
import sys
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[2]/'3d-world-simulator'
sys.path[:0] = [str(root/'scripts'), str(root)]
path = root/'scripts/train_dynamics.py'
text = path.read_text()
for old, new, count in (('dtype=torch.bfloat16', 'dtype=torch.float16', 2),
                        ('                loss.backward()', '                SCALER.scale(loss).backward()', 1),
                        ('            torch.nn.utils.clip_grad_norm_', '            SCALER.unscale_(opt)\n            torch.nn.utils.clip_grad_norm_', 1),
                        ('            opt.step()', '            SCALER.step(opt)\n            SCALER.update()', 1)):
    assert text.count(old) == count, old
    text = text.replace(old, new)
torch.backends.cudnn.benchmark = True
print('GPU', torch.cuda.get_device_name(), 'fp16 with loss scaling', sys.argv[1:], flush=True)
exec(compile(text, str(path), 'exec'), dict(__name__='__main__', __file__=str(path), SCALER=torch.amp.GradScaler('cuda')))
