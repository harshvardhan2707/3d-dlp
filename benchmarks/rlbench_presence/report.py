"""Compare all four matched runs and preserve separate center and RGB measurements."""
import json
from pathlib import Path

base=Path('runs/rlbench_presence4k')
data=[]
reference=None
for encoder in ['dense','sparse']:
    for gate in ['learned','always']:
        path=base/encoder/gate
        meta=json.loads((path/'manifest.json').read_text())
        inputs=(meta['frames'],meta['prior_sha256'])
        if reference is None: reference=inputs
        assert inputs==reference
        for epoch in [0,1,6,12]:
            summary=json.loads((path/f'summary_epoch{epoch:02}.json').read_text())
            for part,metrics in summary.items():
                data.append(dict(encoder=encoder,presence=gate,epoch=epoch,part=part,**metrics))
(base/'comparison.json').write_text(json.dumps(data,indent=2))
html=['<!doctype html><html lang="en"><meta charset="utf-8"><title>RLBench particle presence</title><style>body{max-width:1080px;margin:2em auto;padding:0 1em;font:16px/1.5 system-ui}img{width:100%;max-width:912px}table{border-collapse:collapse}td,th{padding:.4em .7em;border-bottom:1px solid #ccc;text-align:left}</style><h1>RLBench particle presence</h1><p>Matched 5-task training, epoch 12. Test regions come from recorded Push Buttons hand and finger labels. Nearby centers are active and within 5 cm of a surface in 3D. Visibility uses RGB norm ≥ 0.25.</p><table><tr><th>Encoder</th><th>Presence</th><th>Region</th><th>Frames with nearby center</th><th>Visible from nearby slots</th><th>All foreground</th><th>Full reconstruction</th><th>Full RGB MAE</th></tr>']
for r in data:
    if r['epoch']==12:
        html.append('<tr>'+''.join('<td>'+str(v)+'</td>' for v in [r['encoder'],r['presence'],r['part'],f"{r['near_frames']}/{r['frames']}",*[f"{r[k]:.1%}" for k in ('nearby_fg_visible','fg_visible','full_visible')],f"{r['full_mae']:.3f}"])+'</tr>')
html.append('</table><h2>Push Buttons · episode 5 · frame 55</h2>')
for arm in ['dense','sparse']:
    for condition in ['learned','always']:
        html.append(f'<h3>{arm.title()} · {condition} presence</h3><img src="{arm}/{condition}/frame_epoch12.png">')
(base/'index.html').write_text(''.join(html)+'</html>')
