"""Build the offline viewer and two fixed-camera comparison sheets."""
import base64
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'benchmarks/aloha_box'))
from episode_reconstruction import SurfaceView

out=root/'examples/rlbench_always_on'
data={name:json.loads((out/(name.lower()+'.json')).read_text()) for name in ('Dense','Sparse')}
assert data['Dense']['clouds']['obs']==data['Sparse']['clouds']['obs']
assert data['Dense']['proposal_ids']==data['Sparse']['proposal_ids']
assert data['Dense']['proposals']==data['Sparse']['proposals']
view=SurfaceView(64,data['Dense']['bounds'])
def uri(pic):
    buf=io.BytesIO()
    pic.save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
def font(size):
    return ImageFont.truetype(str(next(Path(sys.prefix).glob('lib/python*/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'))),size)
def panel(d,key):
    ids,rgb=d['clouds'][key]
    colors=np.zeros((3,64**3),np.float32)
    mask=np.zeros(64**3,bool)
    if ids:
        mask[ids]=True
        colors[:,ids]=np.array(rgb).T/255
    return Image.fromarray(np.rint(view.image(colors,mask)[0]*255).astype('uint8'))
def points(draw,coords,colors,r=3):
    for (u,v),color in zip(view.project(np.array(coords)[:,::-1].T).T,colors):
        draw.ellipse((u-r,v-r,u+r,v+r),fill=color,outline='#192637')
def draw_boxes(pic,d):
    pen=ImageDraw.Draw(pic)
    signs=np.array(list(itertools.product((-1,1),repeat=3)))
    for c,h,color in zip(d['centers'],d['half'],d['palette']):
        corners=view.project((c+signs*h)[:,::-1].T).T
        for i in range(8):
            for bit in (1,2,4):
                if not i&bit:pen.line([tuple(corners[i]),tuple(corners[i|bit])],fill=color)
    points(pen,d['centers'],d['palette'],2)
def sheet(title,subtitle,headings):
    width=110+228*len(headings)
    img=Image.new('RGB',(width,595),'white')
    pen=ImageDraw.Draw(img)
    pen.text((15,10),title,font=font(23),fill='#182f42')
    pen.text((15,45),subtitle,font=font(14),fill='#475b6a')
    for i,h in enumerate(headings):
        pen.text((112+i*228,82),h,font=font(16),fill='#233c51')
    for i,row in enumerate(data):
        pen.text((14,200+i*236),row,font=font(19),fill='#182f42')
    return img
scene=sheet('Always-on particles · Push Buttons','Test episode 5, frame 55  /  Epoch 12  /  24 of 24 gates on  /  Predicted RGB norm ≥ 0.25',
            ['Observed voxels','Reconstructed RGB','Foreground RGB','Masked background','Particle assignments','Centers and boxes'])
props=sheet('Where the proposals land','Magenta = labeled hand and fingers. Orange = K-means. Blue = retained anchors. Multicolor = refined centers.',
            ['Observed + gripper','All 64 proposals','24 selected proposals','24 final centers'])
images={}
for row,(name,d) in enumerate(data.items()):
    tiles=[panel(d,k) for k in ('obs','rec','fg','background','assign','obs')]
    draw_boxes(tiles[-1],d)
    for i,tile in enumerate(tiles):
        scene.paste(tile,(108+i*228,108+236*row))
    images[name]=dict(obs=uri(tiles[0]),rec=uri(tiles[1]))
    for i,key in enumerate((None,'proposals','selected','centers')):
        tile=tiles[0].copy()
        pen=ImageDraw.Draw(tile)
        grip=d['clouds']['grip'][0]
        xyz=[[n%64,n//64%64,n//4096] for n in grip]
        for u,w in view.project(np.array(xyz)[:,::-1].T).T:
            pen.ellipse((u-1,w-1,u+1,w+1),fill='#f5286b')
        if key:
            colors=d['palette'] if i==3 else [['#d68a18','#007eaf'][i-1]]*len(d[key])
            points(pen,d[key],colors,2)
        props.paste(tile,(108+i*228,108+236*row))
scene.save(out/'decomposition.png')
props.save(out/'proposals.png')
for entry in images.values():entry['sheet']=uri(scene)
page=(Path(__file__).with_name('view.html')).read_text()
lib=next(Path(sys.prefix).glob('lib/python*/site-packages/plotly/package_data/plotly.min.js')).read_text()
for key,val in [('@@DATA@@',json.dumps(data,separators=(',',':'))),('@@IMAGES@@',json.dumps(images)),('@@PROPOSAL@@',uri(props)),('@@LIB@@',lib)]:
    page=page.replace(key,val)
(out/'index.html').write_text(page)
