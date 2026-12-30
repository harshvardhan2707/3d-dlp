"""Export the actual decoder fields for one predefined example per task."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parents[2]
backend, _, dataset = sys.argv[1:4]
stage = sys.argv[4] if len(sys.argv)>4 else None
if stage:
    assert dataset=="aloha" and stage in ("preview","final")
cache = (root/"runs/aloha_presence4k/visuals"/stage if stage else root/"runs/task_occupancy_clips"/dataset)
cache.mkdir(parents=True,exist_ok=True)

def rlbench():
    spec = importlib.util.spec_from_file_location("presence_training",Path(__file__).with_name("train.py"))
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    net = run.m.build("cuda")
    state = torch.load(run.out/"last.pt",weights_only=True,map_location="cpu")
    assert state["epoch"]==12
    run.m.restore_projection(net,state["model"],"cuda")
    run.disable_presence(net)
    net.load_state_dict(state["model"],strict=True)
    del state
    frames = set(tuple(k) for k in json.loads((run.out/"manifest.json").read_text())["frames"])
    bound = [[-.6,-.65,.7],[1.2,.65,1.85]]
    rows = []
    for task in run.tasks:
        if task in ("push_buttons","close_jar"):
            folder = root/"data"/("rlbench" if task=="push_buttons" else "rlbench_close_jar")
            split, ep, label = "test", 5, "Test episode"
        else:
            folder = root/"data/blend20k"/task
            split, ep, label = "train", 5, "Unused frame in training episode"
        with np.load(folder/f"{split}_{ep:03}.npz") as f:
            eligible = [i for i,t in enumerate(f['frames']) if split=='test' or (task,ep,int(t)) not in frames]
            i = next(i for i in eligible if f['frames'][i]==55) if task=="push_buttons" else eligible[len(eligible)//2]
            a,b = f['offsets'][i:i+2]
            rows.append((task,ep,int(f['frames'][i]),label,bound,f['indices'][a:b],f['colors'][a:b]))
    return net, rows, 6000

def aloha():
    sys.path.append(str(Path.home()/"oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages"))
    src=root/"runs/gs_ref/source/sparse"
    sys.path.insert(0,str(src))
    from modules import modules
    if backend == 'dense':
        spec=importlib.util.spec_from_file_location("reference_dense",root/"3d-dlp/modules/vision_modules_dense.py")
        dense=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dense)
        modules.Encoder=dense.Encoder
    from voxel_models import DLP
    sys.path.insert(0,str(root/"benchmarks/aloha_box"))
    from train_all import restore_projection
    path=root/"runs/aloha_all"/backend
    cfg=json.loads((path/"config.json").read_text())
    state=torch.load(path/"last.pt",map_location="cpu",weights_only=True,mmap=True)
    assert state["backend"]==backend and state["config"]==cfg
    steps=state["step"]
    net=DLP(**cfg['model']).cuda()
    restore_projection(net,state['model'],'cuda')
    net.load_state_dict(state['model'],strict=True)
    return net,aloha_rows(),steps

def aloha_rows():
    folder=root/'data/voxel_cache/aloha_rgb64_full'
    data=json.loads((folder/'manifest.json').read_text())
    rows=[]
    for task in data['task_order']:
        ep=next(e for e in data['splits']['val']['episodes'] if e['task']==task)
        path=folder/ep['path']
        t=ep['frames']//2
        off,ids,rgb=[np.load(path/(k+'.npy'),mmap_mode='r') for k in ('offsets','indices','rgb')]
        a,b=off[t:t+2]
        rows.append((task,ep['episode'],t,'Validation episode',data['bounds_xyz'][task],ids[a:b],rgb[a:b]))
    return rows

def always_aloha():
    spec=importlib.util.spec_from_file_location("presence_training",Path(__file__).with_name("train.py"))
    run=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    net=run.m.build("cuda")
    state=torch.load(run.out/("preview.pt" if stage=="preview" else "last.pt"),map_location="cpu",weights_only=True)
    if stage=="final":
        assert state["epoch"]==12
    steps=state["step"] if stage=="preview" else 6000
    run.m.restore_projection(net,state['model'],"cuda")
    run.disable_presence(net)
    net.load_state_dict(state['model'],strict=True)
    return net,aloha_rows(),steps

with torch.inference_mode():
    net,rows,steps = rlbench() if dataset=="rlbench" else (always_aloha() if stage else aloha())
    net.eval()
    for task,ep,t,split,bounds,idx,colors in rows:
        obs=np.zeros((3,64**3),dtype=np.float32)
        obs[:,idx]=colors.T
        x=torch.from_numpy(obs.reshape(1,3,64,64,64)).cuda()
        # Replay the previous Push Buttons example's cached proposals; use one
        # shared seed to generate priors on the other previously unscored frames.
        meta=None
        if task=="push_buttons":
            bank=torch.load(root/'runs/rlbench/test_prior.pt',map_location='cpu',weights_only=True)
            i=bank['keys'].index((ep,t))
            meta={k:v[i:i+1].cuda() for k,v in bank['meta'].items()}
        torch.manual_seed(42)
        if stage:
            # Both encoders decode the exact same 64 candidate centers.
            prior_file=cache/(task+'_prior.pt')
            if backend=="dense":
                kp,cov=net.prior_module.encode_prior(x)
                torch.save(dict(kmeans_kp=kp.cpu(),kmeans_cov=cov.cpu()),prior_file)
            meta={k:v.cuda() for k,v in torch.load(prior_file,weights_only=True).items()}
        p=net(x,deterministic=True,meta=meta)
        def arr(key,*shape):return p[key].cpu().numpy().reshape(shape)
        gate=arr('obj_on',24)
        alpha=arr('alpha_masks',24,-1)
        bgmask=arr('bg_mask',-1)
        fg=arr('dec_objects',3,-1).T
        bg=arr('bg_rgb',3,-1).T*bgmask[:,None]
        rec=arr('rec_rgb',3,-1).T
        np.testing.assert_allclose(fg+bg,rec,atol=1e-6)
        occ=1-bgmask
        np.testing.assert_allclose(np.minimum(1,alpha.sum(0)),occ,atol=2e-6)
        if dataset=="rlbench" or stage:assert np.all(gate==1)
        sel=np.flatnonzero(occ>=.25)
        owner=alpha[:,sel].argmax(0)
        pack=dict(ep=ep,frame=t,split=split,bounds=bounds,steps=steps,
                  obs_id=idx,obs_rgb=np.rint(colors.clip(0,1)*255).astype('uint8'),
                  gate=gate,center=(arr('z',24,3)+1)*32-.5,half=p['z_scale'].sigmoid().reshape(24,3).cpu().numpy()*32,
                  prior=arr('kp_p',64,3),selected=arr('z_base',24,3),occ_id=sel,owner=owner,
                  mse=np.mean((rec[idx]-colors)**2))
        for name,img in [('rec',rec),('fg',fg),('bg',bg)]:
            ids=np.flatnonzero(np.linalg.norm(img,axis=1)>=.25)
            pack[name+'_id']=ids
            pack[name+'_rgb']=np.rint(img[ids].clip(0,1)*255).astype('uint8')
        np.savez_compressed(cache/f'{task}_{backend}.npz',**pack)
        print(task,backend,steps,len(sel),int((gate>.5).sum()),flush=True)
    if stage=="final":
        from aloha_eval import evaluate
        evaluate(root,net,backend,cache)
