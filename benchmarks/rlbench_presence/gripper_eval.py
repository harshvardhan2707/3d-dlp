"""Count hand/finger coverage and measure FG light supplied by nearby active slots."""
from collections import defaultdict
import numpy as np
import torch
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw, ImageFont


@torch.inference_mode()
def evaluate(m,net,out,epoch,condition):
    from episode_reconstruction import SurfaceView
    net.eval()
    ds=m.Frames('test')
    ds.load()
    bounds=np.array([[-.6,-.65,.7],[1.2,.65,1.85]])
    span=bounds[1]-bounds[0]
    view=SurfaceView(64,bounds)
    view.rgb_threshold=.25
    labels={}
    with np.load(m.root/'runs/gripper_check/poses.npz') as pose_file:
        poses=dict(pose_file)
    for ep in range(25):
        codes=np.load(m.root/f'runs/gripper_check/pure_{ep}.npy')
        with np.load(m.data/f'test_{ep:03}.npz') as cache:
            for f,a,b in zip(cache['frames'],cache['offsets'][:-1],cache['offsets'][1:]):
                labels[ep,int(f)]=codes[a:b]
    rows=[]
    for start in range(0,len(ds.scored),2):
        ids=ds.scored[start:start+2]
        x,_,meta=ds.batch(ids,'cuda')
        p=net(x,meta=meta,deterministic=True)
        for j,idx in enumerate(ids):
            ep,f=ds.keys[idx]
            v,rgb=ds.rows[idx]
            codes=labels[ep,f]
            xyz=np.column_stack((v%64,v//64%64,v//4096))
            radius=np.linalg.norm(bounds[0]+(xyz+.5)*span/63-poses[str(ep)][f,:3],axis=1)
            centers=(p['z'].reshape(-1,24,3)[j].cpu().numpy()+1)*31.5
            active=p['obj_on'].reshape(-1,24)[j].cpu().numpy()>.5
            if condition=='always':assert active.all()
            if (ep,f)==(5,55):
                font=ImageFont.truetype('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf',15)
                sheet=Image.new('RGB',(912,268),'white')
                pen=ImageDraw.Draw(sheet)
                obs=np.zeros(64**3,bool)
                obs[v]=True
                for col,(name,vol,mask) in enumerate([('Observed + centers',x[j],obs),('Reconstruction',p['rec'][j],None),('Foreground',p['dec_objects'][j],None),('Masked background',(p['bg_mask']*p['bg_rgb'])[j],None)]):
                    pic=Image.fromarray(np.uint8(view.image(vol.reshape(3,-1).cpu().numpy(),mask)[0]*255))
                    if col==0:
                        draw=ImageDraw.Draw(pic)
                        for u,w in view.project(centers[active,::-1].T).T:
                            draw.ellipse((u-2,w-2,u+2,w+2),fill='#21e878',outline='#154e30')
                    sheet.paste(pic,(228*col,38))
                    pen.text((228*col+5,8),name,font=font,fill='black')
                sheet.save(out/f'frame_epoch{epoch:02}.png')
            for part,sel in [('hand',(codes==35)&(radius<.16)),('fingers',np.isin(codes,[31,34])&(radius<.09))]:
                if not sel.any():continue
                vox=v[sel].astype(np.int64)
                near=(cKDTree(xyz[sel]*span/63).query(centers*span/63)[0]<=.05)&active
                fg=p['dec_objects'].reshape(-1,3,64**3)[j,:,vox]
                rec=p['rec'].reshape(-1,3,64**3)[j,:,vox]
                alpha=p['alpha_masks'].reshape(-1,24,64**3)[j,:,vox]
                colors=p['rgb_obj'].reshape(-1,24,3,64**3)[j,:,:,vox]
                pieces=colors*(alpha/(alpha.sum(0)+1e-6))[:,None]
                torch.testing.assert_close(pieces.sum(0),fg,rtol=1e-4,atol=1e-5)
                local=pieces[torch.as_tensor(near,device=x.device)].sum(0)
                row=dict(episode=ep,frame=f,part=part,n=len(vox),active=int(active.sum()),near_count=int(near.sum()),
                         fg_visible=int((fg.norm(dim=0)>=.25).sum()),full_visible=int((rec.norm(dim=0)>=.25).sum()),
                         nearby_fg_visible=int((local.norm(dim=0)>=.25).sum()),
                         full_abs_error=float((rec-torch.as_tensor(rgb[sel].T,device=x.device)).abs().sum()))
                rows.append(row)
        del p
    m.write_json(out/f'frames_epoch{epoch:02}.json',rows)
    groups=defaultdict(list)
    for r in rows:groups[r['part']].append(r)
    summary={}
    for key,group in groups.items():
        n=sum(r['n'] for r in group)
        summary[key]=dict(frames=len(group),voxels=n,near_frames=sum(r['near_count']>0 for r in group),
            full_mae=sum(r['full_abs_error'] for r in group)/(3*n),
            **{k:sum(r[k] for r in group)/n for k in ['fg_visible','full_visible','nearby_fg_visible']})
    m.write_json(out/f'summary_epoch{epoch:02}.json',summary)
    print('Held-out:',epoch,summary,flush=True)
