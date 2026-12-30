"""Render fixed-frame turntables with synchronized views for both encoders."""
import colorsys
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[2]
dataset=sys.argv[1]
tasks={'rlbench':['push_buttons','close_jar','open_drawer','reach_and_drag','turn_tap'],
       'aloha':['box','cloth','assembly','pusht']}[dataset]
names={'pusht':'Push-T','box':'Box Packing','cloth':'Cloth','assembly':'Assembly'}
name=lambda t:names.get(t,t.replace('_',' ').title())
folder=root/'runs/task_occupancy_clips'/dataset
out=root/'examples/task_occupancy'
stage=sys.argv[2] if len(sys.argv)>2 else None
if stage:
    assert dataset=='aloha' and stage in ('preview','final')
    folder=root/'runs/aloha_presence4k/visuals'/stage
    out=root/'examples/aloha_always_on'/stage
out.mkdir(parents=True,exist_ok=True)
ffmpeg=next((Path.home()/'oc-hybrid-runtime/envs/render').glob('lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*'))
WIDTH,HEIGHT,FPS=1440,768,12
ink='#142c3b'
muted='#466279'
fonts=Path(sys.prefix)/'lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf'
def font(sz,bold=False):return ImageFont.truetype(str(fonts/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),sz)
f12,f16,f19,f22,f32=font(14),font(17),font(19,True),font(22,True),font(32,True)
palette=np.uint8([np.round(np.array(colorsys.hsv_to_rgb((i*.618+.01)%1,.77,.82))*255) for i in range(24)])
signs=np.array(list(itertools.product((-1,1),repeat=3)))
def xyz(ids):return np.column_stack([ids%64,ids//64%64,ids//4096])
class Scene:
    def __init__(self,path):
        with np.load(path) as z:self.v=dict(z)
        v=self.v
        self.fields={k:(xyz(v[k+'_id']),v[k+'_rgb']) for k in ('obs','rec','bg','fg')}
        self.fields['occ']=(xyz(v['occ_id']),palette[v['owner']])
        # Color only the visible reconstruction, applying the same opacity cutoff as the volume view.
        ids, inside, visible = np.intersect1d(v['occ_id'],v['rec_id'],return_indices=True)
        assigned=np.full((len(v['rec_id']),3),165,np.uint8)
        assigned[visible]=palette[v['owner'][inside]]
        self.fields['assigned']=(xyz(v['rec_id']),assigned)
        self.active=np.flatnonzero(v['gate']>.5)
        count=np.bincount(v['owner'],minlength=24)
        self.slot=int(self.active[count[self.active].argmax()]) if len(self.active) else int(count.argmax())
        keep=v['owner']==self.slot
        self.fields['one']=(xyz(v['occ_id'][keep]),palette[v['owner'][keep]])
        self.fields['context']=(self.fields['obs'][0],(v['obs_rgb']*.47+255*.53).astype('uint8'))
        self.fields['faint']=(self.fields['obs'][0],(v['obs_rgb']*.16+255*.84).astype('uint8'))
        self.boxes=v['center'][:,None,:]+v['half'][:,None,:]*signs
        self.span=np.diff(v['bounds'],axis=0)[0]
        self.count=count
        anchors=v['selected']
        match=(anchors[:,None,:]==v['prior'][None,:,:]).all(2)
        if match.shape!=(24,64) or not (match.sum(1)==1).all() or match.any(0).sum()!=24:
            raise ValueError(f"Cannot identify the 24 retained proposals for {path}")
        self.other_proposals=(v['prior'][~match.any(0)]+1)*31.5
    def project(self,pts):
        return (pts-self.origin)*self.span/63 @ self.axes
    def tile(self,k,w,h,azimuth):
        obs=self.fields['obs'][0]
        cam=np.array([np.cos(azimuth)*.87,np.sin(azimuth)*.87,.49])
        cam/=np.linalg.norm(cam)
        right=np.cross([0,0,1],cam); right/=np.linalg.norm(right)
        self.axes=np.stack([right,-np.cross(cam,right),cam],axis=1)
        # Use the same observed extent and physical aspect ratio for both rows.
        self.origin=(obs.max(0)+obs.min(0))/2
        obs_projected=self.project(obs)
        lo,hi=obs_projected[:,:2].min(0),obs_projected[:,:2].max(0)
        # Keep all predicted boxes visible in the box panels, including outliers.
        if k in ('boxes','one','occ'):
            corners=self.project(shared_corners)
            lo=np.minimum(lo,corners[:,:2].min(0)); hi=np.maximum(hi,corners[:,:2].max(0))
        overlay=k in ('overlay_obs','overlay_rec')
        if overlay:
            ext=self.project(overlay_extent)[:,:2]
            lo=np.minimum(lo,ext.min(0)); hi=np.maximum(hi,ext.max(0))
        mid=(lo+hi)/2; zoom=min((w-34)/max(hi[0]-lo[0],.01),(h-32)/max(hi[1]-lo[1],.01))
        def screen(points):
            p=self.project(points)
            return np.rint((p[:,:2]-mid)*zoom+[w/2,h/2]).astype(int),p[:,2]
        canvas=np.full((h,w,3),255,np.uint8)
        def splat(field):
            pts,rgb=self.fields[field]
            if len(pts)==0:return
            uv,depth=screen(pts)
            order=np.argsort(depth,kind='stable')
            x,y=uv[order].T
            ok=(x>=0)&(y>=0)&(x<w)&(y<h)
            lookup=np.zeros((h,w),np.float32)
            np.maximum.at(lookup,(y[ok],x[ok]),np.flatnonzero(ok)+1)
            r=max(1,min(5,round(zoom*self.span.min()/63*.56)))
            winner=cv2.dilate(lookup,np.ones((2*r+1,2*r+1),np.uint8)).astype(int)
            sel=winner>0
            canvas[sel]=rgb[order[winner[sel]-1]]
        if k in ('boxes','prior','selected'):splat('context')
        elif k=='one':splat('faint');splat('one')
        elif overlay:splat('obs' if k=='overlay_obs' else 'rec')
        else:splat(k)
        if overlay:
            # Paint the wires first so they never cover the proposal or center glyphs.
            wires=canvas.copy()
            for slot in self.active:
                uv,_=screen(self.boxes[slot])
                color=tuple(map(int,palette[slot]))
                for i in range(8):
                    for bit in (1,2,4):
                        if not i&bit:
                            cv2.line(wires,tuple(uv[i]),tuple(uv[i|bit]),color,2,cv2.LINE_AA)
            cv2.addWeighted(wires,.54,canvas,.46,0,dst=canvas)
            for point in screen(self.other_proposals)[0]:
                cv2.drawMarker(canvas,tuple(point),(55,34,14),cv2.MARKER_DIAMOND,8,3,cv2.LINE_AA)
                cv2.drawMarker(canvas,tuple(point),(255,180,32),cv2.MARKER_DIAMOND,8,1,cv2.LINE_AA)
            for point in screen((self.v['selected']+1)*31.5)[0]:
                cv2.circle(canvas,tuple(point),6,(10,48,64),3,cv2.LINE_AA)
                cv2.circle(canvas,tuple(point),6,(40,221,249),2,cv2.LINE_AA)
            for slot in self.active:
                point=tuple(screen(self.v['center'][slot:slot+1])[0][0])
                cv2.drawMarker(canvas,point,(20,24,29),cv2.MARKER_TILTED_CROSS,12,4,cv2.LINE_AA)
                cv2.drawMarker(canvas,point,(255,255,255),cv2.MARKER_TILTED_CROSS,12,2,cv2.LINE_AA)
                cv2.circle(canvas,point,2,tuple(map(int,palette[slot])),-1,cv2.LINE_AA)
        if k in ('boxes','one'):
            for slot in (self.active if k=='boxes' else [self.slot]):
                coord,_=screen(self.boxes[slot])
                color=tuple(map(int,palette[slot]))
                for i in range(8):
                    for bit in (1,2,4):
                        if not i&bit:cv2.line(canvas,tuple(coord[i]),tuple(coord[i|bit]),color,1 if k=='boxes' else 2,cv2.LINE_AA)
                uv,_=screen(self.v['center'][slot:slot+1])
                cv2.circle(canvas,tuple(uv[0]),4,(255,255,255),-1,cv2.LINE_AA)
                cv2.circle(canvas,tuple(uv[0]),3,color,-1,cv2.LINE_AA)
        if k in ('prior','selected'):
            for n,uv in enumerate(screen((self.v[k]+1)*31.5)[0]):
                color=(208,115,19) if k=='prior' else (5,113,174)
                cv2.circle(canvas,tuple(uv),4,(255,255,255),-1,cv2.LINE_AA)
                cv2.circle(canvas,tuple(uv),3,color,-1,cv2.LINE_AA)
        return Image.fromarray(canvas)
def backdrop(title,sub):
    image=Image.new('RGB',(WIDTH,HEIGHT),'white')
    pen=ImageDraw.Draw(image)
    pen.text((27,16),title,font=f32,fill=ink);pen.text((29,64),sub,font=f16,fill=muted)
    return image,pen
def frame(t,models,phase,angle):
    boxes=phase=="boxes"
    first=models[0].v
    header=('RLBench' if dataset=='rlbench' else 'ALOHA')+'  /  '+name(t)
    caption=f"{first['split']}  ·  episode {first['ep']}  ·  frame {first['frame']}  ·  "+(f"always-on presence, {int(first['steps']):,} updates" if stage or dataset=='rlbench' else 'learned presence, different checkpoint update counts')
    image,pen=backdrop(header,caption)
    if phase in ('overlay_obs','overlay_rec'):
        layer='Observed RGB' if phase=='overlay_obs' else 'Reconstructed RGB'
        pen.text((29,112),layer+' with particle overlays',font=f22,fill=ink)
        for j,s in enumerate(models):
            x=30+j*706
            pen.text((x,166),['Dense encoder','Sparse encoder'][j],font=f22,fill=ink)
            pen.text((x,199),f"{len(s.active)} active particles  /  {int(s.v['steps']):,} updates",font=f16,fill=muted)
            image.paste(s.tile(phase,675,427,angle),(x,237))
        pen.line((720,162,720,653),fill='#dce5e9')
        y=705
        for x,shape,label in [(32,'diamond','40 other proposals'),(348,'ring','24 retained proposals'),
                              (700,'cross','Active particle centers'),(1047,'box','Active particle boxes')]:
            if shape=='diamond':
                pen.polygon([(x+8,y-7),(x+15,y),(x+8,y+7),(x+1,y)],fill='#ffb420',outline='#624417')
            elif shape=='ring':pen.ellipse((x,y-7,x+14,y+7),outline='#009bb3',width=3)
            elif shape=='cross':
                pen.line([(x+1,y-6),(x+13,y+6)],fill=ink,width=3)
                pen.line([(x+13,y-6),(x+1,y+6)],fill=ink,width=3)
            else:pen.rectangle((x,y-6,x+17,y+6),outline='#9852c2',width=2)
            pen.text((x+26,y-13),label,font=f19,fill=ink)
        return image
    fields=['occ','boxes','one'] if boxes else ['obs','rec','fg','bg']
    titles=['Object occupancy','Active 3D bounding boxes','Largest assigned particle'] if boxes else ['Observed voxels','Reconstructed RGB','Foreground RGB','Masked background RGB']
    if phase=="proposals":
        fields=["prior","selected","assigned"]
        titles=["64 K-means proposals","24 retained anchors","Particle assignments on RGB"]
    w=(WIDTH-148)//len(fields)
    for i,title in enumerate(titles):
        pen.text((145+i*w,109),title,font=f22,fill=ink)
    for j,s in enumerate(models):
        y=151+j*267
        pen.text((22,y+66),['Dense','Sparse'][j],font=f22,fill=ink)
        pen.text((22,y+99),f"{len(s.active)} / 24 on",font=f16,fill=muted)
        pen.text((22,y+126),f"{int(s.v['steps']):,} steps",font=f12,fill=muted)
        for i,k in enumerate(fields):
            image.paste(s.tile(k,w-4,235,angle),(138+i*w,y))
            if k=='occ':
                pen.text((145+i*w,y+225),f"{len(s.v['occ_id'])/64**3:.1%} of the voxel grid",font=f12,fill=muted)
            if k=='one':
                pen.text((145+i*w,y+225),f"Slot {s.slot+1}   ·   {s.count[s.slot]:,} assigned voxels",font=f12,fill=muted)
        pen.line((23,y+261,WIDTH-24,y+261),fill='#dee6eb')
    footer=('Color = highest gated-alpha slot at voxels with combined foreground opacity ≥ 0.25. Boxes = predicted decoder patch extents.'
            if boxes else 'Recorded occupancy for input. Predicted RGB shown at vector norm ≥ 0.25. Foreground + masked background = reconstruction before thresholding.')
    if phase=='proposals':
        footer='Gray = visible reconstructed voxels below the foreground opacity cutoff. Colors match slot IDs within each model.'
    pen.text((28,709),footer,font=f16,fill=ink)
    return image
def endcard():
    title='RLBench' if dataset=='rlbench' else 'ALOHA'
    image,p=backdrop(title+'  /  Dense and sparse training','Same-condition measurements for the encoder comparison')
    rows=([('Training frames / tasks','4,000 / 5','4,000 / 5'),('Optimizer updates','6,000','6,000'),
           ('Elapsed, update 1 to 6,000','174.4 min','100.9 min'),('Frames with a center near the hand','344 / 508','352 / 508'),
           ('Hand voxels visible in foreground','14.4%','16.1%'),('Finger voxels visible in foreground','0.96%','6.85%')]
          if dataset=='rlbench' else [('Training frames / tasks','207,463 / 4','207,463 / 4'),('Updates per epoch','51,866','51,866'),
           ('Epoch 2 training time','16.17 h','9.76 h'),('Epoch 2 validation PSNR','24.95 dB','24.97 dB'),
           ('Epoch 2 occupied RGB MSE','0.03211','0.03163'),('Updates in visualized checkpoint','132,000','230,000')])
    if stage:
        rows=[('Training frames / tasks','4,000 / 4','4,000 / 4'),
              ('Optimizer updates',f"{int(first_steps):,}",f"{int(first_steps):,}"),
              ('Active slots on each shown frame','24 / 24','24 / 24')]
        for j,r in enumerate(summary):
            rows.append((name(r['task'])+' · observed RGB MSE',*[f"{a['observed_rgb_mse']:.4f}" for a in r['models']]))
    for x,label in [(770,'Dense'),(1080,'Sparse')]:p.text((x,143),label,fill=ink,font=f32)
    for i,row in enumerate(rows):
        y=226+i*65
        for x,val in zip((30,770,1080),row):p.text((x,y),val,font=f22,fill=ink)
        p.line((28,y+44,1398,y+44),fill='#dee6eb')
    note=('Hand and finger evaluation on held-out Push Buttons. Nearby means within 5 cm. FG RGB norm cutoff 0.25.'
          if dataset=='rlbench' else 'Epoch 2 scores cover 11,914 validation frames. Video checkpoints were saved later and at different update counts.')
    if stage:
        note='Each MSE uses recorded occupied voxels on the single validation frame shown for that task.'
    p.text((30,695),note,font=f16,fill=muted)
    return image

path=out/(dataset+'.mp4')
cmd=[str(ffmpeg),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}',
     '-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','18',
     '-pix_fmt','yuv420p','-movflags','+faststart',str(path.with_suffix('.partial.mp4'))]
summary=[]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for t in tasks:
        models=[Scene(folder/f'{t}_{arm}.npz') for arm in ('dense','sparse')]
        a,b=models
        first_steps=int(a.v['steps'])
        if stage:
            assert first_steps==int(b.v['steps']) and all(np.all(s.v['gate']==1) for s in models)
            np.testing.assert_array_equal(a.v['prior'],b.v['prior'])
            np.testing.assert_allclose(a.v['selected'],b.v['selected'])
        assert np.array_equal(a.v['obs_id'],b.v['obs_id']) and np.array_equal(a.v['obs_rgb'],b.v['obs_rgb'])
        shared_corners=np.concatenate([s.boxes[s.active].reshape(-1,3) for s in models]+[(signs+1)*31.5])
        overlay_extent=np.concatenate([a.fields['obs'][0]]+
            [positions for s in models for positions in (s.boxes[s.active].reshape(-1,3),
             (s.v['prior']+1)*31.5,s.fields['rec'][0])])
        summary.append(dict(task=t,episode=int(a.v['ep']),frame=int(a.v['frame']),split=str(a.v['split']),
                            models=[dict(encoder=arm,active=int(len(s.active)),alpha_voxels=len(s.v['occ_id']),
                                         observed_rgb_mse=float(s.v['mse'])) for arm,s in zip(('dense','sparse'),models)]))
        for group,n in [('overlay_obs',36),('overlay_rec',24),('rgb',28),('boxes',36),('proposals',24)]:
            for f in range(n):
                az=-2.17+.36*math.sin(2*math.pi*f/n)
                im=frame(t,models,group,az)
                if group=='overlay_obs' and f==0:im.save(out/(dataset+'_'+t+'_overlay.png'))
                if group=='boxes' and f==0:im.save(out/(dataset+'_'+t+'_boxes.png'))
                proc.stdin.write(im.tobytes())
    card=endcard().tobytes()
    for _ in range(4*FPS):proc.stdin.write(card)
    proc.stdin.close()
    if proc.wait():raise RuntimeError('Video encoding failed')
path.with_suffix('.partial.mp4').replace(path)
(out/(dataset+'_frames.json')).write_text(json.dumps(summary,indent=2))
print(path,flush=True)
