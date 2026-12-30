"""Check training completeness and render the recorded test tensors after Slurm training."""
import json
import math
from pathlib import Path
import sys
import statistics

import torch
# Keep the CUDA environment's torch and use the DLP environment for plotting.
sys.path.append('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages')
import matplotlib.pyplot as plt
from episode_reconstruction import ROOT, require_slurm, SurfaceView


def report(folder):
    require_slurm()
    path, = folder.glob('batch*/summary.json')
    out = path.parent
    config = json.loads((out/'config.json').read_text())
    splits = json.loads((out/'splits.json').read_text())
    rows = json.loads((out/'epochs.json').read_text())
    n = config['num_epochs']
    batch = config['batch_size']
    assert n == 100 and [r['epoch'] for r in rows] == list(range(1, n+1))
    assert all(r['steps'] == math.ceil(len(splits['train'])/batch) for r in rows)
    total = sum(r['steps'] for r in rows)
    last = torch.load(out/'saves/last.pt', map_location='cpu', weights_only=False, mmap=True)
    assert last['epoch'] == n - 1
    assert max(int(s['step']) for s in last['optimizer']['state'].values()) == total
    summary = json.loads(path.read_text())
    hardware = [json.loads(p.read_text()) for p in out.glob('hardware_*.json')]
    gpu = ', '.join(sorted({h['name'] for h in hardware}))
    figure, axes = plt.subplots(2,2,figsize=(10,6))
    for ax,(section,key,title) in zip(axes.flat, [
            ('training','loss','Training loss'), ('validation','val_loss','Validation loss'),
            ('validation','masked_color_psnr','Validation masked PSNR (dB)'),
            ('validation','occ_iou','Validation occupancy IoU')]):
        ax.plot([r['epoch'] for r in rows],[r[section][key] for r in rows],color='#176d79')
        ax.set(xlabel='Epoch',title=title)
        ax.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(out/'curves.png',dpi=150)
    plt.close(figure)
    lines=['# Historical dense round-table run','',
           'Revision `cde6803` with the recovered round-table configuration and local scans 09–12. '
           'The original augmentation count and split manifest are unavailable. '
           'The historical model caps the number of foreground candidates at 16 for this patch size.',
           '', f'{n} epochs, {total:,} optimizer steps, batch size {batch}, {gpu}. '
           f'The split contains {len(splits["train"])} training, {len(splits["val"])} validation and '
           f'{len(splits["test"])} test rearrangements. Each scan may appear across splits.',
           '',f'Median training time after warmup was {statistics.median(r["train_seconds"] for r in rows[1:]):.1f} '
           f'seconds per epoch. Peak allocated training memory was {max(r["peak_train_mib"] for r in rows)/1024:.2f} GiB.',
           '', '## Test scores with deterministic latent decoding', '',
           '| Selection | Epoch | Masked PSNR (dB) | IoU | Active ≥0.5 | Active ≥0.9 | Mean RGB at target |',
           '|---|---:|---:|---:|---:|---:|---:|']
    labels = [('epoch_015','Epoch 15'),('epoch_100','Epoch 100'),
              ('best_val','Best validation PSNR'),('best','Lowest training loss')]
    for label,title in labels:
        res=json.loads((out/f'{label}_test.json').read_text())
        assert [r['name'] for r in res['examples']] == splits['test']
        m=res['mean']
        epoch=15 if label=='epoch_015' else summary[label]['epoch']
        lines.append(f'| {title} | {epoch} | {m["masked_psnr"]:.3f} | {m["iou"]:.3f} | '
                     f'{m["active_05"]:.2f} | {m["active_09"]:.2f} | {m["predicted_rgb"]:.3f} |')
    lines += ['',f'Target mean RGB was {m["target_rgb"]:.3f}. Active counts omit the background latent.',
              '', '![Training and validation curves](curves.png)', '', '## Matched held-out reconstructions', '',
              'Depth-tested opaque voxels with a shared RGB magnitude threshold of 0.1 and no brightness adjustment.', '']
    view=SurfaceView(64,[[-1]*3,[1]*3])
    test=splits['test']
    fig,axes=plt.subplots(3,4,figsize=(11,8))
    for i,name in enumerate([test[0],test[len(test)//2],test[-1]]):
        for j,(label,title) in enumerate([('epoch_015','Target'),*labels[:3]]):
            sample=torch.load(out/f'{label}_{name}.pt', map_location='cpu',weights_only=True)
            assert sample['presence'].numel()==16
            x=sample['target' if j==0 else 'prediction']
            mask=x.square().sum(0).sqrt()>.1
            ax=axes[i,j]
            ax.imshow(view.image(x.numpy(),mask.numpy())[0],interpolation='nearest')
            ax.set_title(name if j==0 else title,fontsize=10)
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(out/'comparisons.png',dpi=160)
    plt.close(fig)
    lines += ['![Reconstruction examples](comparisons.png)', '', '[Epoch data](epochs.json) · [Split](splits.json)']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    report(ROOT/'runs/rgbd_round_table'/sys.argv[1])
