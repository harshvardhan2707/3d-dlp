"""Print quality and move-test scores side by side (reads saved JSON only). usage: compare.py RUN..."""
import json,os,sys
B='runs/particle_opacity4k/'; N=sys.argv[1:]
r=lambda v:f'{100*v:5.1f}'
print('QUALITY')
for n in N:
    p=B+f'screen/{n}/score.json'
    if not os.path.exists(p): print(n,'no score'); continue
    d=json.load(open(p)); s=d['groups']['all']; b=d['groups']['box']; c=d['cut']; h=d['history']
    arm=b if f'arm/found@{c}' in b else s
    print(f"{n:19s} cut {c} IoU {s[f'iou@{c}']:.3f} surf {s['surface/sq']:.4f} grip {s['gripper/sq']:.4f} arm {s['arm/sq']:.4f} gripfound {r(arm[f'gripper/found@{c}'])} armfound {r(arm[f'arm/found@{c}'])} active {s['active']:.1f} ms/update {(h[-1]['seconds']-h[4]['seconds'])/(h[-1]['step']-h[4]['step'])*1000:.0f}",{t:round(d['groups'][t][f'iou@{c}'],3) for t in('box','cloth','assembly','pusht')})
print('MOVE TEST, every particle near the object, cutoff .25')
D={n:json.load(open(B+f'edit_cut0.25_on0/{n}.json')) for n in N if os.path.exists(B+f'edit_cut0.25_on0/{n}.json')}
for n,d in D.items():
    s=[x for x in d['scenes'] if x['index']<200]; g=sorted(v for x in s for v in x['gate']); q=lambda f:g[int(f*(len(g)-1))]; T=sum(x['table'] for x in s)
    print(f"{n:19s} gate p10/50/90/max {q(.1):.3f} {q(.5):.3f} {q(.9):.3f} {q(1):.3f} | table found {r(sum(x['table_found'] for x in s)/T)} bg alone {r(sum(x['table_background'] for x in s)/T)} | weak voxels {r(sum(x['weak'] for x in s)/max(1,sum(x['slots'] for x in s)))}")
for part in('gripper/box','lifted/all','lifted/box','lifted/cloth','lifted/assembly','lifted/pusht'):
    print(part)
    for n,d in D.items():
        s=d['groups'][part]; w=s['near']
        v=[x['near/stay']/x['near/leave'] for x in d['rows'] if x['index']<200 and x['part']==part.split('/')[0] and part.split('/')[1] in('all',x['task']) and x['near/leave']>20]
        print(f"  {n:19s} found {r(s['found'])} bg {r(s['background_alone'])} left {r(w['left_behind'])} arrived {r(w['arrived'])} restlost {r(w['rest_lost'])} extra {r(w['extra'])} ok {sum(a<.25 for a in v)}/{len(v)}")
