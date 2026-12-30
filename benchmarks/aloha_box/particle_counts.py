"""Score both original epoch-50 Box Packing encoders on the full held-out cache."""
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from PIL import ImageFont

from train import ROOT,CachedBox
from render_reconstructions import load_model
from episode_reconstruction import SurfaceView,require_slurm

require_slurm()
frozen=ROOT/'runs/gs_ref/source/sparse'
sys.path.insert(0,str(frozen))
sys.path.insert(0,str(ROOT/'benchmarks/multitask3000'))
from compare_history import compare_frame
out=ROOT/'examples/box_packing/particle_counts_epoch50'
out.mkdir(exist_ok=True)
models={}
for backend,job in [('dense',4234499),('sparse',4234498)]:
    folder=ROOT/f'runs/aloha_box/{backend}_{job}'
    for line in (folder/'code_sha256.txt').read_text().splitlines():
        digest,name=line.split()
        if name.startswith('3d-dlp/'):
            source=frozen/Path(name).relative_to('3d-dlp')
            if not source.exists():source=ROOT/name
            assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
    models[backend]=load_model(backend,folder,json.loads((folder/'config.json').read_text()))
    assert any('SparseConv' in type(m).__name__ or 'SubMConv' in type(m).__name__ for m in models[backend].modules())==(backend=='sparse')
cache=ROOT/'data/voxel_cache/box_rgb64_stride30'
manifest=json.loads((cache/'manifest.json').read_text())
data=CachedBox(cache,'val',manifest)
bounds=np.array(manifest['bounds_xyz'])
span=bounds[1]-bounds[0]
view=SurfaceView(64,bounds)
view.rgb_threshold=.25
font=ImageFont.truetype('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf',16)
rows=[]
counts=[]
sparse_gates=[]
hook=models['sparse'].register_forward_hook(lambda m,a,p:sparse_gates.append(p['obj_on'].reshape(24).cpu().numpy()))
with ExitStack() as stack, torch.inference_mode():
    labels={ep:stack.enter_context(h5py.File(ROOT/f'data/processed/box/val/episode_{ep}.hdf5'))['labels'] for ep in manifest['splits']['val']['episodes']}
    for i in range(len(data)):
        rgb,occ,key=data[i]
        ep,frame=map(int,key)
        mask=occ.numpy().ravel()
        lab=labels[ep]
        assert np.allclose(lab.attrs['bounds'],bounds)
        regions={}
        for label in ('gripper','robot'):
            ds=lab[label+'/1']
            shape=np.array(ds.attrs['shape'])
            pts=np.argwhere(np.unpackbits(ds[frame],count=int(shape.prod())).reshape(shape))
            ids=np.ravel_multi_index(np.floor((pts+.5)/shape*63).astype(int).T,(64,)*3)
            regions[label]=np.unique(ids[mask[ids]])
        regions['arm']=np.setdiff1d(regions.pop('robot'),regions['gripper'])
        regions['all observed']=np.flatnonzero(mask)
        x=rgb[None].float().cuda()
        torch.manual_seed(42)
        p=models['dense'](x,deterministic=True)
        panel,metrics=compare_frame(p,[('sparse',models['sparse'])],x,mask,rgb.numpy().reshape(3,-1),regions,view,span,'box',ep,frame,font,'dense')
        rows.extend(metrics)
        for name,g in [('dense',p['obj_on'].reshape(24).cpu().numpy()),('sparse',sparse_gates.pop())]:
            counts.append(dict(backend=name,episode=ep,frame=frame,gt02=int((g>.2).sum()),gt05=int((g>.5).sum()),gt08=int((g>.8).sum()),soft=float(g.sum())))
        if (ep,frame) in [(3,0),(53,150),(94,270)]:panel.save(out/f'episode_{ep}_frame_{frame}.png')
hook.remove()
for name in models:
    group=[r for r in counts if r['backend']==name]
    print(name,'frames',len(group),'episodes',len(labels),'mean gates', {k:np.mean([r[k] for r in group]) for k in ('gt02','gt05','gt08','soft')},'range',np.percentile([r['gt05'] for r in group],[0,50,100]))
    for region in regions:
        sub=[r for r in rows if r['model']==name and r['region']==region]
        n=sum(r['n'] for r in sub)
        print(region,len(sub),'near',sum(r['nearby'] for r in sub), {k:round(100*sum(r[k] for r in sub)/n,2) for k in ['input','rec','fg','bg','fg_assigned']},'rec_mae',sum(r['rec_mae']*r['n'] for r in sub)/n)
delta=np.array([b['gt05']-a['gt05'] for a,b in zip(counts[::2],counts[1::2])])
print('Sparse fewer / same / more', (delta<0).sum(),(delta==0).sum(),(delta>0).sum())
(out/'results.json').write_text(json.dumps(dict(counts=counts,surfaces=rows)))
