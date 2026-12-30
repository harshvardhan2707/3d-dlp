"""Matched RLBench ablation of learned per-particle presence, with per-voxel alpha retained."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'benchmarks/multitask_blend'))
from paired import TrainingFrames, base, m, tasks, dataset as dataset_name
from gripper_eval import evaluate

condition=sys.argv[2]
assert condition in ('always','learned') and m.arm in ('dense','sparse')
out=root/'runs'/f'{dataset_name}_presence4k'/m.arm/condition
out.mkdir(exist_ok=True,parents=True)
m.out=out
m.cfg.update(num_epochs=12,beta_obj=0. if condition=='always' else .02)


def disable_presence(net):
    enc=net.encoder_module
    assert not enc.interaction_obj_on
    attributes=enc.particle_enc.particle_attribute_enc
    assert attributes.with_obj_on
    attributes.with_obj_on=False
    attributes.obj_on_head=None

    def constant_presence(module,inputs,stats):
        one=torch.ones_like(stats['mu'][...,:1])
        # Upstream slots, BG encoder mask, decoder, and KL mask all see the same 1.
        for name in ('obj_on','z_obj_on','mu_obj_on'):
            stats[name]=one
        # Fixed prior placeholders make the presence KL identically zero.
        stats['obj_on_a']=torch.full_like(one,m.cfg['obj_on_alpha'])
        stats['obj_on_b']=torch.full_like(one,m.cfg['obj_on_beta'])
        return stats

    attributes.register_forward_hook(constant_presence)


def dataset():
    ds=TrainingFrames()
    bank=torch.load(base/'train_prior.pt',weights_only=True,map_location='cpu')
    assert bank['keys']==ds.keys
    from frames import balanced_ids
    selected=[]
    for task in tasks:
        groups={}
        for i,(name,episode,frame) in enumerate(ds.keys):
            if name==task:
                groups.setdefault(episode,[]).append(i)
        ordered=[groups[e] for e in sorted(groups)]
        if dataset_name=='aloha':
            for indices,local in zip(ordered,balanced_ids([len(g) for g in ordered],1000)):
                selected.extend(indices[j] for j in local)
        else:
            assert len(ordered)==100
            for indices in ordered:
                assert len(indices)>=8
                selected.extend(indices[j] for j in np.linspace(0,len(indices)-1,8,dtype=int))
    ds.rows=[ds.rows[i] for i in selected]
    ds.keys=[ds.keys[i] for i in selected]
    ds.prior={k:v[selected] for k,v in bank['meta'].items()}
    assert len(set(ds.keys))==4000 and set(Counter(t for t,e,f in ds.keys).values())=={4000//len(tasks)}
    return ds


def run():
    ds=dataset()
    net=m.build('cuda')
    net.load_state_dict(torch.load(base/'initial.pt',weights_only=True,map_location='cpu'),strict=True)
    if condition=='always':
        disable_presence(net)
    m.seed()
    x,mask,meta=ds.batch([0,1],'cuda')
    with torch.no_grad():
        net.eval()
        pred=net(x,meta=meta,with_loss=True,deterministic=True,gt_occ_mask=mask,beta_obj=m.cfg['beta_obj'])
        gates=pred['obj_on'].reshape(2,24)
        if condition=='always':
            assert torch.all(gates==1) and pred['loss_dict']['loss_kl_obj_on'].abs().item()<1e-6
        print('preflight gates',gates.sum(-1).tolist(),flush=True)
    del pred,gates,x,mask,meta
    m.write_json(out/'manifest.json',dict(tasks=tasks,frames=ds.keys,seed=42,epochs=12,
                 batch_size=8,microbatch=4,presence=condition,backend=m.arm,
                 prior_sha256=hashlib.sha256(ds.prior['kmeans_kp'].numpy().tobytes()+ds.prior['kmeans_cov'].numpy().tobytes()).hexdigest()))
    opt=torch.optim.Adam(net.parameters(),lr=m.cfg['lr'],betas=m.cfg['adam_betas'],eps=m.cfg['adam_eps'],weight_decay=m.cfg['weight_decay'])
    checkpoint=out/'last.pt'
    start=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=True,map_location='cpu')
        net.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        start=saved['epoch']
        del saved
    if dataset_name=="rlbench" and start==0 and not (out/"summary_epoch00.json").exists():
        evaluate(m,net,out,0,condition)
    for epoch in range(start,12):
        net.train()
        order=torch.randperm(4000,generator=torch.Generator().manual_seed(43+epoch)).tolist()
        for j in range(0,4000,8):
            step=epoch*500+j//8+1
            torch.manual_seed(420000+step)
            opt.zero_grad(set_to_none=True)
            for k in (0,4):
                x,mask,meta=ds.batch(order[j+k:j+k+4],'cuda')
                p=net(x,meta=meta,gt_occ_mask=mask,warmup=epoch==0,with_loss=True,
                      beta_kl=m.cfg['beta_kl'],kl_balance=m.cfg['kl_balance'],beta_rec=1.,beta_obj=m.cfg['beta_obj'])
                value=p['loss_dict']['loss']
                gates=p['obj_on'].detach().reshape(4,24)
                if condition=='always':
                    assert torch.all(gates==1) and p['loss_dict']['loss_kl_obj_on'].abs()<1e-6
                assert torch.isfinite(value)
                (value/2).backward()
                del p
            opt.step()
            if dataset_name=="aloha" and step==100:
                m.save(dict(model=net.state_dict(),step=step),out/"preview.pt")
            if step==1 or step%25==0:
                status=dict(step=step,total=6000,epoch=epoch+1,active=float((gates>.5).float().sum(-1).mean()),
                            loss_last_microbatch=float(value.detach()),utc=m.utc(),job=m.job)
                m.write_json(out/'status.json',status)
                print(status,flush=True)
        if dataset_name=="rlbench" and epoch+1 in (1,6,12):
            evaluate(m,net,out,epoch+1,condition)
        m.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch+1),checkpoint)

if __name__=='__main__':
    run()
