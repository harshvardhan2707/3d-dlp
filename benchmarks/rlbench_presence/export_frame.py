"""Export a matched single-frame inspection of an always-on checkpoint."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from PIL import ImageColor

spec = importlib.util.spec_from_file_location("presence_training", Path(__file__).with_name("train.py"))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
m = run.m
out = m.root / "examples/rlbench_always_on"
out.mkdir(exist_ok=True)
checkpoint = torch.load(run.out/"last.pt", weights_only=True, map_location="cpu")
assert checkpoint["epoch"] == 12
net = m.build("cuda")
m.restore_projection(net, checkpoint["model"], "cuda")
run.disable_presence(net)
net.load_state_dict(checkpoint["model"], strict=True)
net.eval()
del checkpoint
ds = m.Frames("test")
ds.load()
ep, frame = 5, 55
idx = ds.keys.index((ep, frame))
start = ds.scored.index(idx) // 2 * 2
ids = ds.scored[start:start+2]
j = ids.index(idx)
x, _, meta = ds.batch(ids, "cuda")
bounds = np.array([[-.6,-.65,.7],[1.2,.65,1.85]])
v, colors = ds.rows[idx]
with np.load(m.data/f"test_{ep:03}.npz") as cache:
    a,b = cache["offsets"][np.where(cache["frames"]==frame)[0][0]:][:2]
codes = np.load(m.root/f"runs/gripper_check/pure_{ep}.npy")[a:b]
pose = np.load(m.root/"runs/gripper_check/poses.npz")[str(ep)][frame,:3]
vox = np.column_stack((v%64,v//64%64,v//4096))
dist = np.linalg.norm(bounds[0]+(vox+.5)*np.diff(bounds,axis=0)/63-pose,axis=1)
hand = (codes==35)&(dist<.16)
grip = hand | (np.isin(codes,[31,34]) & (dist<.09))
palette = ['#e6194b','#009c68','#df9300','#4363d8','#ef6827','#853ab9','#009cac','#d538a3',
           '#709e16','#ad6274','#00726f','#9b73d7','#99551a','#88444b','#447895','#798126',
           '#cb5673','#114c91','#649886','#662659','#95764e','#1883b4','#ba4682','#456247']
cmap = np.array([ImageColor.getrgb(c) for c in palette]+[(165,175,180)])
def cloud(ids, colors):
    return [ids.astype(int).tolist(), np.rint(colors.clip(0,1)*255).astype('uint8').tolist()]
with torch.inference_mode():
    p = net(x, meta=meta, deterministic=True)
    def field(k, *shape):
        return p[k].reshape(len(ids),*shape)[j].cpu().numpy()
    gate = field('obj_on',24)
    assert np.all(gate == 1)
    centers = field('z',24,3)
    prior = meta['kmeans_kp'][j].cpu().numpy()
    selected = field('z_base',24,3)
    ordinal = np.linalg.norm(selected[:,None]-prior,axis=-1).argmin(1)
    assert len(set(ordinal)) == 24 and np.allclose(selected, prior[ordinal])
    alpha = field('alpha_masks',24,-1)
    bg = field('bg_mask',-1)
    rec = field('rec_rgb',3,-1).T
    fg = field('dec_objects',3,-1).T
    background = field('bg_rgb',3,-1).T*bg[:,None]
    np.testing.assert_allclose(fg+background,rec,atol=1e-6)
    rgb = field('rgb_obj',24,3,-1)
    denom = alpha.sum(0)+1e-6
    pieces = rgb*(alpha/denom)[:,None,:]
    np.testing.assert_allclose(pieces.sum(0).T,fg,atol=2e-6)
    def visible(arr):
        sel = np.flatnonzero(np.linalg.norm(arr,axis=1)>=.25)
        return cloud(sel,arr[sel])
    clouds = dict(obs=cloud(v,colors),grip=cloud(v[grip],colors[grip]),
                  rec=visible(rec),fg=visible(fg),background=visible(background))
    surface = np.array(clouds['rec'][0],dtype=int)
    owner = alpha[:,surface].argmax(0)
    owner[bg[surface]>.5] = -1
    clouds['assign'] = [surface.tolist(),cmap[owner].tolist()]
    for i in range(24):
        clouds['slot'+str(i)] = visible(pieces[i].T)
    # Pick the strongest contributor on labeled gripper voxels for the latent edit.
    edit = int(pieces[:,:,v[grip]].sum((1,2)).argmax())
    z = p['z'].clone()
    z.reshape(len(ids),24,3)[j,edit,0] += .2
    changed = net.decode_all(z,p['z_scale'],p['z_features'],p['obj_on'],p['z_depth'],
                             p['z_bg_features'],p['z_context'])
    edit_rgb = changed['rec_rgb'].reshape(len(ids),3,-1)[j].cpu().numpy().T
    clouds['edited'] = visible(edit_rgb)
    def hand_dist(normalized):
        off = ((normalized[:,None]+1)*31.5-vox[None,hand])*np.diff(bounds,axis=0)/63
        return np.linalg.norm(off,axis=-1).min(1)
    data=dict(frame=['Push Buttons','test',ep,frame],bounds=bounds.tolist(),clouds=clouds,
              owners=owner.tolist(),palette=palette,gate=gate.tolist(),centers=((centers+1)*32-.5).tolist(),
              half=(p['z_scale'].reshape(-1,24,3)[j].sigmoid()*32).cpu().tolist(),
              selected=((selected+1)*31.5).tolist(),proposals=((prior+1)*31.5).tolist(),
              proposal_ids=(ordinal+1).tolist(),edit_slot=edit+1,
              nearest_cm=(100*hand_dist(centers)).round(2).tolist(),
              hand_near=[int((hand_dist(k)<=.05).sum()) for k in (prior,selected,centers)])
    (out/(m.arm+'.json')).write_text(json.dumps(data,separators=(',',':')))
    print(m.arm,'hand near (all / selected / refined)',data['hand_near'],'edit',edit+1,flush=True)
