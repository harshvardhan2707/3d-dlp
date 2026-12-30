"""Build and validate the four-task always-on ALOHA page for a matched checkpoint."""
import ast
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

root=Path(__file__).resolve().parents[2]
stage=sys.argv[1]
step={'preview':100,'final':6000}[stage]
base=root/'runs/aloha_presence4k'
out=root/'examples/aloha_always_on'/stage
frames=json.loads((out/'aloha_frames.json').read_text())
manifests=[json.loads((base/k/'always/manifest.json').read_text()) for k in ('dense','sparse')]
assert manifests[0]['frames']==manifests[1]['frames'] and manifests[0]['prior_sha256']==manifests[1]['prior_sha256']
counts=Counter(t for t,e,f in manifests[0]['frames'])
assert set(counts.values())=={1000} and len(counts)==4
video=cv2.VideoCapture(str(out/'aloha.mp4'))
assert video.get(cv2.CAP_PROP_FPS)==12
for i in range(148*4+48):
    ok,image=video.read()
    assert ok and image.shape==(768,1440,3)
    if i%148==0 and i//148<len(frames):
        ref=cv2.imread(str(out/('aloha_'+frames[i//148]['task']+'_overlay.png')))
        assert np.abs(image.astype('int16')-ref).mean()<4
assert not video.read()[0]
video.release()
rows=[]
for i,r in enumerate(frames):
    task=r['task']
    label={'box':'Box Packing','pusht':'Push-T'}.get(task,task.title())
    assert all(a['active']==24 for a in r['models'])
    def jump(offset,text):
        return f'<button data-t="{(i*148+offset)/12+.05}">{text}</button>'
    links=' '.join(jump(offset,text) for offset,text in [(0,'Observed overlay'),(36,'Reconstructed overlay'),(60,'FG / BG'),(88,'Occupancy & boxes'),(124,'Proposals')])
    mse=' / '.join(f"{a['observed_rgb_mse']:.4f}" for a in r['models'])
    rows.append(f'<tr><th>{label}<small>Episode {r["episode"]} · frame {r["frame"]}</small></th><td>{links} <a href="aloha_{task}_overlay.png">Still</a></td><td>{mse}</td></tr>')
def elapsed(arm):
    # Read actual step timestamps from the array log, independently for each backend.
    candidates=sorted((root/'logs').glob('aloha24_*_'+('0' if arm=='dense' else '1')+'.log'),key=lambda p:p.stat().st_mtime)
    for path in reversed(candidates):
        times={}
        for line in path.read_text().splitlines():
            if line.startswith("{'step':"):
                row=ast.literal_eval(line)
                times[row['step']]=datetime.fromisoformat(row['utc'])
        if 1 in times and step in times:return (times[step]-times[1]).total_seconds()/60
    raise ValueError(f'Missing timestamps for {arm}')
minutes=[elapsed(arm) for arm in ('dense','sparse')]
timing={'step':step,'dense_minutes':minutes[0],'sparse_minutes':minutes[1]}
(out/'timing.json').write_text(json.dumps(timing,indent=2))
heading='Final checkpoints' if stage=='final' else 'Early checkpoints'
html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ALOHA · All 24 particles on</title><style>body{{max-width:1200px;margin:2em auto;padding:0 1em;color:#192e40;font:16px/1.5 system-ui}}video{{width:100%}}th,td{{padding:.55em;text-align:left;border-bottom:1px solid #ccd9df}}small{{display:block}}button{{font:inherit;margin:2px;padding:.3em}}a{{color:#086783}}</style>
<h1>ALOHA · All 24 particles on</h1><p>{heading} at {step:,} updates. Dense on the left and sparse on the right in the overlay views. Both trained on the same 4,000 frames and K-means proposals.</p>
<video controls preload="metadata" poster="aloha_box_overlay.png" src="aloha.mp4"></video>
<p><a href="aloha.mp4">Open MP4</a> · <a href="aloha_frames.json">Frame results</a> · <a href="../rgb_audit/index.html">RGB breakdown without a display cutoff</a></p>
<table><thead><tr><th>Validation example</th><th>Jump to view</th><th>Occupied RGB MSE<br>dense / sparse</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>Elapsed from update 1 to {step:,}: {minutes[0]:.1f} minutes dense, {minutes[1]:.1f} minutes sparse. MSE is measured on the recorded occupied voxels of each shown frame. Display cutoffs are 0.25 for the RGB norm and 0.25 for combined foreground opacity.</p>
<script>const v=document.querySelector('video');for(const b of document.querySelectorAll('button'))b.onclick=()=>{{const seek=()=>{{v.currentTime=Number(b.dataset.t);v.play().catch(()=>{{}})}};if(v.readyState)seek();else{{v.addEventListener('loadedmetadata',seek,{{once:true}});v.load()}}}};</script></html>'''
(out/'index.html').write_text(html)
if stage=='final':
    evaluations={b:json.loads((base/'visuals/final'/(b+'_evaluation.json')).read_text()) for b in ('dense','sparse')}
    (out/'validation.json').write_text(json.dumps(evaluations,indent=2))
    stats=[]
    for arm in ('dense','sparse'):
        score=evaluations[arm]['box']
        stats.append(f'{arm.title()}: a center within 5 cm on {score["frames_with_center_near_gripper"]}/{score["gripper_frames"]} labeled frames, foreground visible on {score["visible_foreground_gripper_voxels"]/score["observed_gripper_voxels"]:.1%} of gripper voxels.')
    detail=' <h2>Held-out evaluation</h2><p>Five frames from each of 40 validation episodes. Box Packing has recorded gripper labels. '+' '.join(stats)+'</p><p><a href="validation.json">Validation metrics by task</a></p>'
    (out/'index.html').write_text(html.replace('<script>',detail+'<script>'))
# Keep a stable entry point that resolves to the latest verified comparison.
latest='final' if (out.parent/'final/index.html').is_file() else stage
landing=out.parent/'index.html'
tmp=landing.with_suffix('.tmp')
tmp.write_text(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={latest}/index.html"><a href="{latest}/index.html">Open the ALOHA always-on comparison</a>')
tmp.replace(landing)
