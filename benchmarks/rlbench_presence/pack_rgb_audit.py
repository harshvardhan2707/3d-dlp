"""Build the raw RGB comparison from all completed matched ALOHA checkpoints."""
import json
from pathlib import Path


def build():
    root=Path(__file__).resolve().parents[2]
    out=root/'examples/aloha_always_on/rgb_audit'
    stages={}
    for stage in (100,2500,6000):
        if all((out/f'{arm}_{stage}.json').exists() for arm in ('dense','sparse')):
            stages[str(stage)]={arm:{r['task']:r for r in json.loads((out/f'{arm}_{stage}.json').read_text())} for arm in ('dense','sparse')}
    options=''.join(f'<option value="{s}">{int(s):,} updates</option>' for s in reversed(list(stages)))
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ALOHA · Raw foreground and background RGB</title><style>body{margin:2rem auto;padding:0 1rem;max-width:1170px;color:#162c3b;font:16px/1.45 system-ui}img{width:100%}select{font:inherit;padding:.3em}table{border-collapse:collapse}th,td{text-align:left;padding:.4em 1em;border-bottom:1px solid #d3dee4}.scroll{overflow:auto}label{margin-right:1em}</style>
<h1>ALOHA · Where the reconstructed RGB comes from</h1><p>Both encoders use all 24 particles. Each panel samples RGB on the same observed surface with no brightness cutoff. Black on that surface means a near-zero predicted contribution. White outside it is the page background.</p>
<p><label>Validation task <select id="task"><option value="cloth">Cloth</option><option value="box">Box Packing</option><option value="assembly">Assembly</option><option value="pusht">Push-T</option></select></label>
<label>Checkpoint <select id="step">OPTIONS</select></label></p><h2>Dense</h2><img id="dense" alt="Dense RGB contributions"><h2>Sparse</h2><img id="sparse" alt="Sparse RGB contributions">
<h2>Recorded surface</h2><div class="scroll"><table><thead><tr><th>Encoder</th><th>Observed mean</th><th>Reconstructed mean</th><th>Foreground mean</th><th>Masked BG mean</th><th>RGB MSE</th><th>Zero BG weight</th></tr></thead><tbody id="measure"></tbody></table></div>
<h2>Display cutoff sweep</h2><p>Recall is the fraction of recorded voxels shown. Precision is the fraction of shown voxels on the recorded surface.</p><div class="scroll"><table><thead><tr><th>Encoder</th><th>RGB norm cutoff</th><th>Recall</th><th>Precision</th></tr></thead><tbody id="thresholds"></tbody></table></div>
<h2>Opacity outside predicted boxes</h2><p id="extrapolation"></p><p>The decoder extends each patch's edge values outside its box. Summed particle opacity, clipped at one, controls how much background RGB reaches the reconstruction.</p>
<script>const data=DATA;const id=x=>document.getElementById(x), pct=x=>(100*x).toFixed(1)+'%';
function view(){const t=id('task').value,s=id('step').value;let rows='',sweep='',outside=[];
for(const b of ['dense','sparse']){const r=data[s][b][t];id(b).src=t+'_'+b+'_'+s+'.png';rows+='<tr><th>'+b+'</th>'+[r.observed_mean,r.rec_mean,r.fg_mean,r.masked_bg_mean,r.occupied_mse].map(x=>'<td>'+x.toFixed(4)+'</td>').join('')+'<td>'+pct(r.saturated_observed)+'</td></tr>';for(const [c,m] of Object.entries(r.cutoffs))sweep+='<tr><th>'+b+'</th><td>'+c+'</td><td>'+pct(m.observed_recall)+'</td><td>'+(m.precision===null?'—':pct(m.precision))+'</td></tr>';outside.push(b+' '+pct(r.outside_box_alpha_fraction));}
id('measure').innerHTML=rows;id('thresholds').innerHTML=sweep;id('extrapolation').textContent='Fraction of total slot opacity contributed outside the respective slot’s predicted box: '+outside.join(', ')+'.';}id('task').onchange=view;id('step').onchange=view;view();</script></html>'''
    (out/'index.html').write_text(page.replace('OPTIONS',options).replace('=DATA;', '='+json.dumps(stages)+';'))


if __name__=='__main__':
    build()
