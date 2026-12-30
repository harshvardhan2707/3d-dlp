"""Decompose raw RGB, visibility, and alpha extrapolation on fixed ALOHA validation frames."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

spec=importlib.util.spec_from_file_location('presence_training',Path(__file__).with_name('train.py'))
run=importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
m=run.m
from episode_reconstruction import SurfaceView

out=m.root/'examples/aloha_always_on/rgb_audit'
out.mkdir(parents=True,exist_ok=True)
cache=m.root/'data/voxel_cache/aloha_rgb64_full'
manifest=json.loads((cache/'manifest.json').read_text())
font=ImageFont.truetype('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf',15)
records=[]
stages=sys.argv[4:] or ['100','2500']
axis=(torch.arange(64,device='cuda')+.5)/32-1
zz,yy,xx=torch.meshgrid(axis,axis,axis,indexing='ij')
coords=torch.stack((xx,yy,zz)).reshape(1,3,-1)
for stage in stages:
    name={'100':'preview.pt','2500':'epoch05.pt','6000':'last.pt'}[stage]
    ck=torch.load(run.out/name,weights_only=True,map_location='cpu',mmap=True)
    assert ck.get('step',500*ck.get('epoch',0))==int(stage)
    net=m.build('cuda')
    m.restore_projection(net,ck['model'],'cuda')
    run.disable_presence(net)
    net.load_state_dict(ck['model'],strict=True)
    net.eval()
    del ck
    for task in run.tasks:
        ep=next(e for e in manifest['splits']['val']['episodes'] if e['task']==task)
        folder=cache/ep['path']
        t=ep['frames']//2
        offsets,indices,colors=[np.load(folder/(k+'.npy'),mmap_mode='r') for k in ('offsets','indices','rgb')]
        a,b=offsets[t:t+2]
        v=indices[a:b].astype(int)
        obs=np.zeros((3,64**3),np.float32)
        obs[:,v]=colors[a:b].T
        mask=np.zeros(64**3,bool);mask[v]=1
        x=torch.from_numpy(obs.reshape(1,3,64,64,64)).cuda()
        meta={k:v.cuda() for k,v in torch.load(m.root/'runs/aloha_presence4k/visuals/preview'/(task+'_prior.pt'),weights_only=True).items()}
        with torch.inference_mode():
            torch.manual_seed(42)
            p=net(x,meta=meta,deterministic=True)
            assert (p['obj_on']==1).all()
            fg=p['dec_objects'].reshape(3,-1)
            raw=p['bg_rgb'].reshape(3,-1)
            bgmask=p['bg_mask'].reshape(-1)
            bg=raw*bgmask
            rec=p['rec_rgb'].reshape(3,-1)
            torch.testing.assert_close(fg+bg,rec)
            alpha=p['alpha_masks'].reshape(24,-1)
            inside=((coords-p['z'].reshape(24,3,1)).abs()<=p['z_scale'].sigmoid().reshape(24,3,1)).all(1)
            outside=~inside.any(0)
            clipped=alpha*inside
            den=clipped.sum(0)
            local_fg=(p['rgb_obj'].reshape(24,3,-1)*(clipped/(den+1e-6))[:,None,:]).sum(0)
            local_bg=raw*(1-den.clamp(max=1))
            def nz_mean(q):return float(q.float().mean())
            row=dict(task=task,encoder=m.arm,step=int(stage),episode=ep['episode'],frame=t,n_observed=len(v),
                     observed_mean=float(obs[:,v].mean()),rec_mean=nz_mean(rec[:,v]),fg_mean=nz_mean(fg[:,v]),
                     masked_bg_mean=nz_mean(bg[:,v]),raw_bg_mean=nz_mean(raw[:,v]),
                     occupied_mse=nz_mean((rec[:,v]-x.reshape(3,-1)[:,v]).square()),
                     saturated_grid=nz_mean(bgmask==0),saturated_observed=nz_mean(bgmask[v]==0),
                     saturated_outside_boxes=nz_mean(bgmask[outside]==0) if outside.any() else None,
                     fraction_outside_all_boxes=nz_mean(outside),
                     outside_box_alpha_fraction=float((alpha*(~inside)).sum()/alpha.sum()),
                     clipped_saturated_grid=nz_mean(den>=1),
                     clipped_occupied_mse=nz_mean(((local_fg+local_bg)[:,v]-x.reshape(3,-1)[:,v]).square()))
            norm=rec.norm(dim=0).cpu().numpy()
            row['cutoffs']={}
            for cutoff in (.10,.25,.4):
                hit=norm>=cutoff
                row['cutoffs'][str(cutoff)]=dict(observed_recall=float(hit[v].mean()),precision=float(mask[hit].mean()) if hit.any() else None,
                                                 predicted_voxels=int(hit.sum()))
            records.append(row)
            # Same measured surface and depth ordering for every column, no RGB threshold.
            view=SurfaceView(64,manifest['bounds_xyz'][task])
            arr=[obs,rec.cpu().numpy(),fg.cpu().numpy(),raw.cpu().numpy(),bg.cpu().numpy()]
            sheet=Image.new('RGB',(1140,294),'white');draw=ImageDraw.Draw(sheet)
            draw.text((6,4),f'{task}  /  {m.arm}  /  {stage} updates  /  validation episode {ep["episode"]}, frame {t}  /  same recorded surface, no RGB cutoff',font=font,fill='#162e42')
            for j,(label,image) in enumerate(zip(['Observed RGB','Reconstructed RGB','Foreground contribution','Raw background RGB','Masked background RGB'],arr)):
                draw.text((6+j*228,39),label,fill='#234058',font=font)
                sheet.paste(Image.fromarray(np.rint(view.image(image,mask)[0]*255).astype('uint8')),(j*228,65))
            sheet.save(out/f'{task}_{m.arm}_{stage}.png')
    del net
    (out/f'{m.arm}_{stage}.json').write_text(json.dumps([r for r in records if r['step']==int(stage)],indent=2))
if m.arm=='sparse':
    from pack_rgb_audit import build
    build()
