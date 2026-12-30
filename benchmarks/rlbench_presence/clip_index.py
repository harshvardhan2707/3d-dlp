"""Package task timestamps, box stills, and measured frame statistics beside the MP4s."""
from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'examples/task_occupancy'
sections=[]
for group,tasks in [('rlbench',['push_buttons','close_jar','open_drawer','reach_and_drag','turn_tap']),
                    ('aloha',['box','cloth','assembly','pusht'])]:
    title='RLBench' if group=='rlbench' else 'ALOHA'
    intro=('Always-on experiment. Both encoders use 24 active slots in every frame. All 24 presence gates equal 1. A slot can still contribute little visible RGB. Training used 4,000 frames across five tasks and 6,000 updates.'
           if group=='rlbench' else 'Earlier four-task experiment with learned presence. Both encoders retain 24 anchors per frame. The active count includes only slots whose final presence score exceeds 0.5. The dense and sparse snapshots are at 132,000 and 230,000 updates respectively. The end card compares training time and validation quality at their last common completed epoch, epoch 2.')
    def jump(t,label):return f'<button data-video="{group}" data-time="{t:.4f}">{label}</button>'
    rows=[]
    for i,task in enumerate(tasks):
        d,s=[np.load(root/f'runs/task_occupancy_clips/{group}/{task}_{arm}.npz') for arm in ('dense','sparse')]
        n={'box':'Box Packing','pusht':'Push-T'}.get(task,task.replace('_',' ').title())
        link=f'{group}_{task}_boxes.png'
        rows.append(f'<tr><th scope="row">{n}<small>{str(d["split"])} · ep {int(d["ep"])} · frame {int(d["frame"])}</small></th><td>'+
                    ' '.join([jump((i*148+off)/12+.05,label) for off,label in [(0,'Observed overlay'),(36,'Reconstructed overlay'),(60,'RGB / FG / BG'),(88,'Occupancy & boxes'),(124,'Proposals')]])+
                    f' <a href="{group}_{task}_overlay.png">Overlay still</a> · <a href="{link}">Occupancy still</a></td><td>{int((d["gate"]>.5).sum())} / {int((s["gate"]>.5).sum())}</td><td>{len(d["occ_id"])/64**3:.1%} / {len(s["occ_id"])/64**3:.1%}</td>'+
                    f'<td>{float(d["mse"]):.4f} / {float(s["mse"]):.4f}</td></tr>')
    sections.append(f'<section><h2>{title}</h2><p>{intro}</p><video id="{group}" controls playsinline preload="metadata" poster="{group}_{tasks[0]}_overlay.png" src="{group}.mp4"></video>'+
                    f'<p><a href="{group}.mp4" download>Download MP4</a> &nbsp; '+jump(len(tasks)*148/12+.05,'Training times & results')+'</p>'+
                    '<div class="scroll"><table><thead><tr><th>Example</th><th>Jump to view</th><th>Active slots<br>dense / sparse</th><th>Foreground volume<br>dense / sparse</th><th>Observed RGB MSE<br>dense / sparse</th></tr></thead><tbody>'+
                    ''.join(rows)+'</tbody></table></div></section>')
html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RLBench and ALOHA · Particle occupancy</title>
<style>*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;margin:32px auto;padding:0 20px;max-width:1180px;color:#192d3b}h1,h2{line-height:1.15}h2{margin-top:35px}video{width:100%;background:#fff;border:1px solid #d2dce0}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:left;padding:8px 6px;border-bottom:1px solid #dbe5e8}th small{display:block;color:#506171;font-weight:400}button{font:inherit;padding:4px 8px;margin:2px;color:#0a4e6b;background:#f2f8fa;border:1px solid #c5d7de;border-radius:4px;cursor:pointer}a{color:#09526e}.scroll{overflow-x:auto}</style>
<h1>3D-DLP particle occupancy</h1><p>Each chapter starts with dense and sparse overlays on the same observed frame, then switches to the reconstructed RGB. Cyan rings mark retained proposals, amber diamonds mark the other proposals, and crosses mark active centers. Object occupancy is combined gated foreground opacity ≥ 0.25. A voxel takes the color of its highest-opacity slot. Predicted RGB uses a separate RGB-norm cutoff of 0.25. The colored wireframes show active particles’ predicted 3D extents (presence above 0.5).</p>'''+''.join(sections)+'''
<script>document.querySelectorAll('button[data-video]').forEach(b=>b.onclick=()=>{const v=document.getElementById(b.dataset.video);document.querySelectorAll('video').forEach(other=>{if(other!==v)other.pause()});const seek=()=>{v.currentTime=Number(b.dataset.time);v.scrollIntoView({block:'center'});v.play().catch(()=>{});};if(v.readyState>=1)seek();else{v.addEventListener('loadedmetadata',seek,{once:true});v.load()}})</script></html>'''
(out/'index.html').write_text(html)
