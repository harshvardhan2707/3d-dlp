"""Same held-out frame per task: target against several short trainings, one shared camera and no brightness scaling.

usage: [SHEET_DATA=rlbench] screen_sheet.py OUTPUT.png RUN[:CUT]...   (CUT defaults to the run's best-IoU cutoff)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'benchmarks/aloha_box'))
from episode_reconstruction import SurfaceView

RL = os.environ.get('SHEET_DATA') == 'rlbench'
folder = root/'runs/particle_opacity4k'/('screen_rl' if RL else 'screen')
bounds = json.loads((root/'data/voxel_cache/aloha_rgb64_full/manifest.json').read_text())['bounds_xyz']
font = ImageFont.truetype(str(root.parent/'oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'), 17)
runs = []
for item in sys.argv[2:]:
    name, _, cut = item.partition(':')
    score = json.loads((folder/name/'score.json').read_text())
    runs.append((name, float(cut) if cut else score['cut'], score['settings']['loss']))
size, tasks = 400, ('push_buttons', 'close_jar', 'turn_tap', 'open_drawer') if RL else ('box', 'cloth', 'assembly', 'pusht')
canvas = Image.new('RGB', (size*(len(runs)+1), (size+4)*4+50), 'white')
draw = ImageDraw.Draw(canvas)
for j, label in enumerate(['Input']+[f"{n}\n{'occupancy' if l == 'voxel' else 'RGB norm'} ≥ {c}" for n, c, l in runs]):
    draw.text((j*size+8, 4), label, font=font, fill='#162e42')
for i, task in enumerate(tasks):
    view = SurfaceView(64, [[-.3, -.5, .6], [.7, .5, 1.6]] if RL else bounds[task])
    for j, run in enumerate([None]+runs):
        with np.load(folder/(run or runs[0])[0]/f'{task}.npz') as f:
            color, solid = (f['rec'], f['sure'] >= run[1]) if run else (f['target'], f['mask'])
        image = view.image(color.astype(np.float32), solid.reshape(-1))[0]
        canvas.paste(Image.fromarray(np.uint8(image*255)).resize((size, size), Image.NEAREST), (j*size, i*(size+4)+50))
out = root/'examples/particle_opacity/screen'/sys.argv[1]
out.parent.mkdir(parents=True, exist_ok=True)
canvas.save(out)
