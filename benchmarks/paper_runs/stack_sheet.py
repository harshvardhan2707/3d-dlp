"""Held-out MimicGen Stack frames: input, original, ours, and which particle draws each voxel.

usage: stack_sheet.py SEED      (examples/paper_runs/stack_seedSEED.png)
Frames are fixed by position (start, middle, end of the test list) plus the frame where OUR model has its worst PSNR.
"""
import json
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from long_run import adapt, build, config, grid, root

seed = sys.argv[1]
sys.argv = sys.argv[:1]
rows = torch.load(root/'data/paper_runs/stack_test.pt', weights_only=False)[::5]
folder = root/'runs/paper_runs/stack'
score = {n: json.loads((folder/n/'scores_final.json').read_text()) for n in (f'original_{seed}', f'ours_{seed}')}
worst = int(np.argmin([r['psnr'] for r in score[f'ours_{seed}']['test_rows']]))
picks = [(len(rows)//10, 'start'), (len(rows)//2, 'middle'), (9*len(rows)//10, 'end'), (worst, 'our worst PSNR')]
font = ImageFont.truetype(str(root.parent/'oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'), 17)
import colorsys
palette = np.array([(.82, .82, .82)]+[colorsys.hsv_to_rgb(k*.618 % 1, .8, .95 if k % 2 else .65) for k in range(24)])  # Slot 0 is the background.
shown = {}
for name in score:
    s = json.loads((folder/name/'settings.json').read_text())
    net, _ = build(config('stack'), 0, folder/name, 'stack')
    from decomposition import assign, watch
    from train_all import restore_projection
    now = adapt(net, s['method'], s['margin'])
    ck = torch.load(folder/name/'final.pt', weights_only=True, map_location='cpu')
    restore_projection(net, ck['model'], 'cuda')
    net.load_state_dict(ck['model'], strict=True)
    watch(net, now, s['method'] == 'ours')
    net.eval()
    for i, _ in picks:
        r = rows[i]
        x = grid([(r['v'], np.asarray(r['color'], np.float32))])
        torch.manual_seed(42+i)
        with torch.inference_mode():
            p = net(x, deterministic=True, warmup=False, with_loss=False)
        rec = p['rec_rgb'].float()
        sure = now['occ'] if s['method'] == 'ours' else rec.norm(dim=1, keepdim=True)
        solid = (sure >= score[name]['cut']).reshape(-1).cpu().numpy()
        slot = assign(p, now)['drawer'].reshape(-1).cpu().numpy()
        assert slot.min() >= 0 and slot.max() <= 24
        shown[name, i] = rec.reshape(3, -1).cpu().numpy(), solid, palette[slot].T.astype(np.float32)
from episode_reconstruction import SurfaceView
view = SurfaceView(64, [[0, 0, 0], [1, 1, 1]])
size, cols = 400, ['Input', 'Original 3D-DLP', 'Ours', 'Original: colored by particle\n(gray = background)', 'Ours: colored by particle\n(gray = background)']
high = 300  # The scene fills only the middle of the picture.
canvas = Image.new('RGB', (size*len(cols), (high+30)*len(picks)+54), 'white')
draw = ImageDraw.Draw(canvas)
for j, c in enumerate(cols):
    draw.text((j*size+8, 4), c, font=font, fill='#162e42')
for i, (n, what) in enumerate(picks):
    r = rows[n]
    color, solid = np.zeros((3, 64**3), np.float32), np.zeros(64**3, bool)
    color[:, r['v']], solid[r['v']] = np.asarray(r['color'], np.float32).T, True
    a, b = shown[f'original_{seed}', n], shown[f'ours_{seed}', n]
    q = {k: score[k]['test_rows'][n] for k in score}
    top = i*(high+30)+54
    draw.text((8, top), f'Frame {n} ({what})   PSNR / IoU: ' + ',  '.join(f"{k.split('_')[0]} {v['psnr']:.1f} / {v['iou@'+str(score[k]['cut'])]:.2f}" for k, v in q.items()), font=font, fill='#162e42')
    for j, (c, s) in enumerate(((color, solid), a[:2], b[:2], (a[2], a[1]), (b[2], b[1]))):
        part = Image.fromarray(np.uint8(view.image(c, s)[0]*255)).crop((35, 95, 183, 206)).resize((size, high), Image.NEAREST)
        canvas.paste(part, (j*size, top+26))
out = root/'examples/paper_runs'
out.mkdir(parents=True, exist_ok=True)
canvas.save(out/f'stack_seed{seed}.png')
print('SAVED', out/f'stack_seed{seed}.png')
