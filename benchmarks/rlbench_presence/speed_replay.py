"""Compare cuDNN TF32 modes on each frozen ALOHA training workload."""
import importlib.util
import json
import statistics
import sys
from pathlib import Path
import numpy as np
import torch

root=Path(__file__).resolve().parents[2]
backend,_,_,work=sys.argv[1:5]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
if work=='new':
    r=module('presence_training',Path(__file__).with_name('train.py'))
    net=r.m.build('cuda')
    ck=torch.load(r.out/'last.pt',map_location='cpu',weights_only=True)
    r.m.restore_projection(net,ck['model'],'cuda')
    r.disable_presence(net)
    net.load_state_dict(ck['model'])
    ds=r.dataset()
    ids=[0,1000,2000,3000,1,1001,2001,3001]
    batches=[ds.batch(ids[j:j+4],'cuda') for j in (0,4)]
    loss=dict(beta_kl=r.m.cfg['beta_kl'],kl_balance=r.m.cfg['kl_balance'],beta_rec=1.,beta_obj=0.)
else:
    sys.path.insert(0,str(root/'benchmarks/aloha_box'))
    from train import CachedBox
    src=root/'runs/gs_ref/source/sparse'
    sys.path.insert(0,str(src))
    from modules import modules
    if backend=='dense':
        modules.Encoder=module('old_dense',root/'3d-dlp/modules/vision_modules_dense.py').Encoder
    from voxel_models import DLP
    from train_all import restore_projection
    path=root/'runs/aloha_box'/('dense_4234499' if backend=='dense' else 'sparse_4234498')
    cfg=json.loads((path/'config.json').read_text())
    ck=torch.load(path/'last.pt',map_location='cpu',weights_only=True)
    net=DLP(**cfg['model']).cuda()
    restore_projection(net,ck['model'],'cuda')
    net.load_state_dict(ck['model'])
    folder=root/cfg['voxel_cache']
    ds=CachedBox(folder,'train',json.loads((folder/'manifest.json').read_text()))
    batch=[ds[i] for i in (0,100,200,300)]
    batches=[(torch.stack([b[0] for b in batch]).float().cuda(),torch.stack([b[1] for b in batch]).cuda(),None)]
    loss=cfg['loss']
del ck
net.train()
native=torch.backends.cudnn.allow_tf32
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False
def stamp():
    e=torch.cuda.Event(enable_timing=True)
    e.record()
    return e
marks=[]
for m in net.modules():
    if type(m).__name__=='Encoder':
        m.register_forward_pre_hook(lambda *_:marks.append(stamp()))
        m.register_forward_hook(lambda *_:marks.append(stamp()))
opt=torch.optim.Adam(net.parameters(),lr=0.)
results=[]
for tf in (False,True):
    torch.backends.cudnn.allow_tf32=tf
    samples=[]
    for j in range(11):
        torch.manual_seed(42+j)
        marks.clear()
        start=stamp()
        opt.zero_grad(set_to_none=True)
        fw=0
        spans=[]
        for x,mask,meta in batches:
            a=stamp()
            out=net(x,meta=meta,with_loss=True,gt_occ_mask=mask,**loss)
            b=stamp()
            (out['loss_dict']['loss']/len(batches)).backward()
            del out
            spans.append((a,b))
        opt.step()
        end=stamp()
        end.synchronize()
        samples.append([start.elapsed_time(end),sum(a.elapsed_time(b) for a,b in zip(marks[::2],marks[1::2])),sum(a.elapsed_time(b) for a,b in spans)])
    results.append(dict(tf32=tf,ms=[round(statistics.median(col),2) for col in zip(*samples[3:])]))
summary=dict(work=work,arm=backend,gpu=torch.cuda.get_device_name(),native_cudnn_tf32=native,results=results)
path=root/'runs/aloha_presence4k/speed_replay'
path.mkdir(exist_ok=True)
(path/f'{work}_{backend}.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)
