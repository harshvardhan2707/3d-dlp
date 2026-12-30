"""Held-out occupancy and gripper measurements for the always-on ALOHA pair."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree


@torch.inference_mode()
def evaluate(root,net,backend,cache):
    folder=root/'data/voxel_cache/aloha_rgb64_full'
    manifest=json.loads((folder/'manifest.json').read_text())
    keys=[]
    results=defaultdict(Counter)
    prior_file=cache/'validation_prior.pt'
    priors=[] if backend=="dense" else torch.load(prior_file,weights_only=True)
    for ep in manifest['splits']['val']['episodes']:
        task=ep['task']
        path=folder/ep['path']
        off,ids,rgb=[np.load(path/(key+'.npy'),mmap_mode='r') for key in ('offsets','indices','rgb')]
        ref=results[task]
        for frame in np.linspace(0,ep['frames']-1,5,dtype=int):
            key=(task,ep['episode'],int(frame))
            a,b=off[frame:frame+2]
            vox=ids[a:b].astype(int)
            target=np.zeros((3,64**3),np.float32)
            target[:,vox]=rgb[a:b].T
            x=torch.from_numpy(target.reshape(1,3,64,64,64)).cuda()
            torch.manual_seed(42000+len(keys))
            if backend=="dense":
                kp,cov=net.prior_module.encode_prior(x)
                priors.append((key,kp.cpu(),cov.cpu()))
            else:
                saved,kp,cov=priors[len(keys)]
                assert saved==key
            keys.append(key)
            p=net(x,meta=dict(kmeans_kp=kp.cuda(),kmeans_cov=cov.cuda()),deterministic=True)
            assert torch.all(p['obj_on']==1)
            rec=p['rec_rgb'].reshape(3,-1).cpu().numpy()
            ref['squared_rgb_error']+=float(((rec[:,vox]-target[:,vox])**2).sum())
            ref['observed_voxels']+=len(vox)
            ref['frames']+=1
            if task!='box':continue
            with h5py.File(root/'data/processed/box/val'/f"episode_{ep['episode']}.hdf5") as f:
                labels=f['labels']
                assert np.allclose(labels.attrs['bounds'],manifest['bounds_xyz'][task])
                ds=labels['gripper/1']
                shape=np.array(ds.attrs['shape'])
                pts=np.argwhere(np.unpackbits(ds[frame],count=int(shape.prod())).reshape(shape))
            loc=np.floor((pts+.5)/shape*63).astype(int)
            labeled=np.intersect1d(vox,np.ravel_multi_index(loc.T,(64,)*3))
            if not len(labeled):continue
            span=np.diff(manifest['bounds_xyz'][task],axis=0)[0]
            xyz=np.column_stack((labeled%64,labeled//64%64,labeled//4096))
            centers=(p['z'].reshape(24,3).cpu().numpy()+1)*31.5
            ref['gripper_frames']+=1
            ref['frames_with_center_near_gripper']+=int((cKDTree(xyz*span/63).query(centers*span/63)[0]<=.05).any())
            fg=p['dec_objects'].reshape(3,-1).cpu().numpy()
            ref['visible_foreground_gripper_voxels']+=int((np.linalg.norm(fg[:,labeled],axis=0)>=.25).sum())
            ref['observed_gripper_voxels']+=len(labeled)
    assert len(keys)==len(set(keys))==200 and all(v['frames']==50 for v in results.values())
    if backend=='dense':torch.save(priors,prior_file)
    for ref in results.values():
        ref['occupied_rgb_mse']=ref['squared_rgb_error']/(3*ref['observed_voxels'])
    (cache/(backend+'_evaluation.json')).write_text(json.dumps(results,indent=2))
