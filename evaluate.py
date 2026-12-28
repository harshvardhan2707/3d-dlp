"""Shared held-out metrics and fixed-view previews for voxel experiments."""
import statistics

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from eval.eval_vox import compute_masked_color_psnr, compute_occupancy_iou
from utils.experiment_log import write_json


OCCUPIED = .3  # best mean IoU cutoff for models that predict occupancy separately


def preview(target, prediction, mask, path, occ=None):
    """Render the highest occupied voxel in each column, with no color correction."""
    image = Image.new('RGB', (960, 352), 'white')
    draw = ImageDraw.Draw(image)
    for i, (rgb, visible, label) in enumerate((
        (target, mask, 'Observed'),
        (prediction, mask, 'RGB at observed surfaces'),
        (prediction, prediction.norm(dim=0) > .25, 'Reconstruction (0.25)') if occ is None else
        (prediction, occ >= OCCUPIED, f'Reconstruction (occupancy {OCCUPIED})')
    )):
        z = visible.size(0) - 1 - visible.flip(0).long().argmax(0)
        pixels = rgb.gather(1, z[None,None].expand(3,1,-1,-1)).squeeze(1)
        pixels[:, ~visible.any(0)] = 1
        data = pixels.permute(1,2,0).clamp(0,1).mul(255).round().byte().cpu().numpy()
        image.paste(Image.fromarray(data).resize((320,320), Image.Resampling.NEAREST), (320*i,32))
        draw.text((320*i+8,8), label, fill='black')
    image.save(path)


@torch.no_grad()
def evaluate(model, dataset, folder, epoch, micro, smoke=False, split='val', above_table=False):
    model.eval()
    rows = []
    for i, (x, mask, ids) in enumerate(DataLoader(dataset, batch_size=micro)):
        x, mask = x.cuda(), mask.cuda()
        torch.manual_seed(100000+i)
        model.posterior_seed = 200000+i
        output = model(x, deterministic=True, gt_occ_mask=mask)
        y = output['rec'].reshape_as(x)
        occ = output.get('occ')
        gates = output['obj_on'].reshape(len(x), -1)
        assert torch.isfinite(y).all()
        if i == 0:
            preview(x[0], y[0], mask[0], folder/'preview.png', None if occ is None else occ[0, 0])
        for j, name in enumerate(ids):
            surface = mask[j]
            visible = y[j].norm(dim=0) > .1 if occ is None else occ[j, 0] >= OCCUPIED
            hits = (visible & surface).sum()
            target = x[j].mean(0)[surface]
            predicted = y[j].mean(0)[surface]
            rows.append(dict(frame=name.tolist() if torch.is_tensor(name) else str(name),
                psnr=float(compute_masked_color_psnr(x[j], y[j])),
                iou=float(compute_occupancy_iou(x[j], y[j]) if occ is None else hits / (visible | surface).sum().clamp_min(1)),
                active=int((gates[j]>.5).sum()),
                sensor_precision=float(hits / visible.sum().clamp_min(1)),
                sensor_recall=float(hits / surface.sum().clamp_min(1)),
                target=float(target.mean()), predicted=float(predicted.mean()),
                brightness_bias=float((predicted-target).mean()),
                brightness_mae=float((predicted-target).abs().mean())))
            if above_table:
                # Cached ALOHA volumes are indexed Z,Y,X. This region includes
                # cloth and robot parts and can miss contact with the table.
                z = torch.arange(surface.size(0), device=surface.device)
                high = z[:, None, None] >= surface.sum((1, 2)).argmax() + 5
                union = ((surface | visible) & high).sum()
                hits = (surface & visible & high).sum()
                rows[-1].update(above_iou=float(hits / union.clamp_min(1)),
                                above_recall=float(hits / (surface & high).sum().clamp_min(1)))
        if smoke:
            break
    summary = {key: statistics.mean(r[key] for r in rows) for key in rows[0] if key != 'frame'}
    path = folder / ('validation.json' if split == 'val' else 'test.json')
    write_json(path, dict(epoch=epoch, split=split, summary=summary, frames=rows))
    return dict(epoch=epoch, n=len(rows), **summary)
