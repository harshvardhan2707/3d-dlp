"""Replay the epoch-50 Box Packing video, varying only display support."""
import csv, hashlib, json, os, subprocess, sys
from pathlib import Path
import h5py,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
from episode_reconstruction import ROOT,RUNS,SurfaceView,cache_dir,require_slurm
from render_reconstructions import load_model
require_slurm()
frozen=ROOT/'runs/gs_ref/source/sparse'
sys.path.insert(0,str(frozen))
from modules import vision_modules
# The archived sparse source and original dense encoder match the training hashes.
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('modules.vision_modules_dense',ROOT/'runs/gs_ref/source/dense/modules/vision_modules.py')
module=module_from_spec(spec);spec.loader.exec_module(module);sys.modules[spec.name]=module
from modules import modules
import voxel_models
for file,sha in [(vision_modules.__file__,'7a83d2b5'),(module.__file__,'551d7a63'),(modules.__file__,'b75cfe57'),(voxel_models.__file__,'173d91f9')]:
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest().startswith(sha),file
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
cache=cache_dir(3)
meta=json.loads((cache/'manifest.json').read_text())
rgb=np.load(cache/'rgb.npy',mmap_mode='r')
occ=np.load(cache/'occ.npy',mmap_mode='r')
view=SurfaceView(64,meta['bounds_xyz'])
models={}
for arm,job in RUNS.items():
    folder=ROOT/f'runs/aloha_box/{arm}_{job}'
    models[arm]=load_model(arm,folder,json.loads((folder/'config.json').read_text()))
out=ROOT/'examples/box_packing/episode_3_thresholds'
out.mkdir(exist_ok=True)
font=ImageFont.truetype(str(next(Path('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf').glob('DejaVuSans.ttf'))),17)
ff=next(Path('/grogu/user/haditya/oc-hybrid-runtime/envs/render/lib/python3.10/site-packages/imageio_ffmpeg/binaries').glob('ffmpeg-linux*'))
old=list(csv.DictReader((out.parent/'episode_3_epoch50_surface/per_frame.csv').open()))
rows=[]
with h5py.File(ROOT/'data/processed/box/val/episode_3.hdf5') as labels, torch.inference_mode(), subprocess.Popen([str(ff),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','980x540','-r','15','-i','-','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'thresholds.mp4')],stdin=subprocess.PIPE) as encoder:
    assert np.allclose(labels['labels'].attrs['bounds'],meta['bounds_xyz'])
    ds=labels['labels/gripper/1'];shape=np.array(ds.attrs['shape'])
    for i in range(len(rgb)):
        x=rgb[i].astype(np.float32)
        gt=np.unpackbits(occ[i],count=64**3).reshape((64,)*3).astype(bool)
        target,_,gtpixels=view.image(x,gt.flatten())
        loc=np.stack(np.where(np.unpackbits(ds[i],count=shape.prod()).reshape(shape)),1)
        grip=np.zeros_like(gt);grip[tuple(np.floor((loc+.5)/shape*63).astype(int).T)]=True;grip &= gt
        sheet=Image.new('RGB',(980,540),'white');draw=ImageDraw.Draw(sheet)
        for j,label in enumerate(['Observed', 'RGB norm ≥ 0.10','RGB norm ≥ 0.25','RGB norm ≥ 0.40']):
            draw.text((55+230*j,8),label,font=font,fill='black')
        def paste(arr,col,row):
            sheet.paste(Image.fromarray((arr.clip(0,1)*255).round().astype('uint8')),(54+230*col,34+240*row))
        for k,(arm,model) in enumerate(models.items()):
            torch.manual_seed(42)
            y=model(torch.from_numpy(x[None]).cuda(),deterministic=True,warmup=False,with_loss=False)['rec_rgb'].reshape_as(torch.from_numpy(x)).cpu().numpy()
            mse=((x[:,gt]-y[:,gt])**2).mean()
            delta=abs(mse-float(old[i][arm+'_occupied_rgb_mse']))
            paste(target,0,k);draw.text((1,130+k*240),arm,font=font,fill='black')
            for j,t in enumerate((.1,.25,.4),1):
                view.rgb_threshold=t
                arr,_,valid=view.image(y)
                paste(arr,j,k)
                mask=np.linalg.norm(y,axis=0)>=t
                shared=gtpixels&valid
                rows.append(dict(frame=i,arm=arm,cutoff=t,brightness=float(arr[shared].mean()),target_brightness=float(target[shared].mean()),pixel_mae=float(np.abs(target[gtpixels]-arr[gtpixels]).mean()),grip_hits=int((mask&grip).sum()),grip_total=int(grip.sum()),iou=float((mask&gt).sum()/(mask|gt).sum()),replay_mse_delta=float(delta)))
        draw.text((54,509),f'Box Packing  /  episode 3  /  frame {i} of 297',font=font,fill='black')
        if i in (0,149,297):sheet.save(out/f'frame_{i:03}.png')
        encoder.stdin.write(sheet.tobytes())
    encoder.stdin.close()
    assert encoder.wait()==0
with (out/'frames.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for arm in models:
    for t in (.1,.25,.4):
        r=[v for v in rows if v['arm']==arm and v['cutoff']==t]
        print(arm,t, {key:round(np.mean([v[key] for v in r]),4) for key in ['brightness','target_brightness','pixel_mae','iou']},'gripper_recall',sum(v['grip_hits'] for v in r)/sum(v['grip_total'] for v in r),'max MSE delta',max(v['replay_mse_delta'] for v in r))
