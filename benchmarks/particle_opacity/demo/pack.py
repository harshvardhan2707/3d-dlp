"""Shrink the exported scenes for the page: float16 decoder weights, and the decoded patches beside each latent."""
import base64
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[3]
src, dst = root/'runs/particle_opacity4k/demo/data', root/'runs/particle_opacity4k/demo/site/data'
dst.mkdir(parents=True, exist_ok=True)
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
for name in sys.argv[1:]:
    d = json.loads((src/f'{name}_decoder.json').read_text())
    d['weights'] = {k: b64(np.frombuffer(base64.b64decode(w['data']), np.float32).astype(np.float16)) for k, w in d['weights'].items() if 'cnn_out_proj' not in k}
    (dst/f'{name}_decoder.json').write_text(json.dumps(d))
    settings = root/f'runs/particle_opacity4k/screen/{name}/score.json'
    options = json.loads(settings.read_text())['settings'] if settings.exists() else {}
    for task in ('box', 'cloth', 'assembly', 'pusht'):
        s = json.loads((src/f'{name}_{task}.json').read_text())
        with np.load(root/f'runs/particle_opacity4k/leak/check_{name}_{task}.npz') as f:
            s['patches'] = b64(f['patch'].astype(np.float32))
        s.update(loss=d['loss'], spread=d['look'], bounded=options.get('bounded', False), honest=options.get('honest', False))
        (dst/f'{name}_{task}.json').write_text(json.dumps(s))
