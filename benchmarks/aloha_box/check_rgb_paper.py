"""Check the paper RGB path and released control on one temporary scene, without training."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not os.environ.get("SLURM_JOB_ID"):
    raise SystemExit("Run via check_rgb_paper.sbatch on a compute node")

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path.cwd()))
sys.path.append('/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/lib/python3.10/site-packages')
if sys.argv[1] == 'dense':
    from modules import vision_modules_dense
    sys.modules['modules.vision_modules'] = vision_modules_dense

import train_dlp_voxel as trainer
from eval.eval_vox import evaluate_validation_voxel
from scripts import real_world_augment_dataset as augment
from scripts.preprocess_realworld_voxels import voxelize_augmented, VoxelGridXYZ

RAW = Path('/grogu/user/haditya/oc-hybrid-runtime/data/uw-rgbd-v2/raw/rgbd-scenes-v2/pc')


def prepare(root):
    grid = VoxelGridXYZ(torch.tensor([[0., 0., 0.], [1., 1., 1.]]), torch.zeros(2, 3), mode="avg_rgb")
    assert grid.occupancy.sum() == 2 and not grid.to_dense().any()
    folder = root / 'augmented'
    folder.mkdir()
    assert augment.process_scene(9, RAW, folder, 6, verbose=False, object_scale_range=(.95, 1.05))
    voxelize_augmented(str(root), save_occupancy=True)
    dataset = trainer.get_point_cloud_dataset("realworld_voxel", str(root / 'voxel_cache'),
                                              tasks=["augmented"], require_occupancy=True)
    batch = next(iter(DataLoader(dataset, batch_size=1)))
    assert batch['fg_mask'].any() and (batch['voxels'].ne(0).any(1) <= batch['fg_mask']).all()
    with patch("datasets.point_cloud_datasets.realworld_ds.load_voxel", return_value=batch["voxels"][0]), \
            patch("torch.load", return_value={}):
        try:
            dataset[0]
        except ValueError as exc:
            assert "Missing geometry mask" in str(exc)
        else:
            raise AssertionError("Accepted a legacy RGB-only cache")
    print("PASS geometry mask, black points, scene 09 augmentation, voxelization and loader")
    return batch


def build(config, root):
    with patch.object(trainer, "get_config", return_value=config), \
            patch.object(trainer, "prepare_logdir", return_value=str(root)), \
            patch.object(trainer, "save_code_backup", return_value="No backup for checks"), \
            patch.object(trainer, "wandb"):
        return trainer.train_dlp_pc().cuda().eval()


def check(config, root, batch):
    model = build(config, root)
    paper = bool(config.get('rgb_paper_components'))
    km = model.prior_module.rgb_km
    assert (km.keep_top, km.sample_m, km.iters) == ((4000, 2048, 5) if paper else (80000, 50000, 30))
    assert abs(model.mu_scale_prior.sigmoid().item() - (.125 if paper else .09375)) < 2e-6
    assert abs(model.logvar_scale_p.exp().sqrt().item() - (.15 if paper else .3)) < 1e-6
    assert abs(model.logvar_offset_p.exp().sqrt().item() - .1) < 1e-6
    vox = batch["voxels"].cuda()
    mask = batch["fg_mask"].cuda()
    if paper:
        alpha = torch.tensor([.5, .25], device=vox.device).view(1, 2, 1, 1, 1, 1)
        rgb = torch.eye(3, device=vox.device)[:2].view(1, 2, 3, 1, 1, 1)
        gate = torch.tensor([[.5, 1.]], device=vox.device)
        _, bg, fg, _ = model.decoder_module.composite_rgb(alpha, rgb, gate)
        torch.testing.assert_close(fg.flatten(), vox.new_tensor([.5, .5, 0.]))
        assert bg.item() == .5
        _, bg, fg, _ = model.decoder_module.composite_rgb(alpha.half(), rgb.half(), gate.half() * 0)
        assert bg.item() == 1 and (fg == 0).all()
        black = torch.zeros(2, 3, 4, 4, 4, device=vox.device)
        occupied = torch.zeros_like(black[:, 0], dtype=torch.bool)
        occupied[1, 0, 0, 0] = True
        black[1, :, -1, -1, -1] = 1
        kp, cov, _ = km(black, occupancy=occupied)
        assert kp.isfinite().all() and cov.isfinite().all()
        torch.testing.assert_close(kp[0], torch.zeros_like(kp[0]))
        torch.testing.assert_close(kp[1], -torch.ones_like(kp[1]))
    out = model(vox, deterministic=True, with_loss=True, gt_occ_mask=mask)
    assert out["kp_p"].shape[-2] == 64 and out["obj_on"].numel() == 24
    with torch.no_grad():
        pred = out['rec'].reshape_as(vox)
        diff = pred - vox
        color = ((diff - diff.mean(1, keepdim=True)).square() * mask[:, None]).sum()
        expected = diff.square().sum() + 500 * color
        alpha = out['alpha_masks'].reshape(1, 24, 1, 64, 64, 64)
        total = alpha.sum(1)
        bg = 1 - total.clamp(max=1.)
        obj = out['rgb_obj'].reshape(1, 24, 3, 64, 64, 64)
        fg = (alpha * obj).sum(1) / (total + (1e-9 if paper else 1e-6))
        rec = bg * out['bg'].reshape_as(vox) + ((1 - bg) * fg if paper else fg)
        torch.testing.assert_close(pred, rec, atol=2e-6, rtol=1e-5)
        if paper:
            assert pred.min() >= 0 and pred.max() <= 1.000001 and (total == 0).any()
        else:
            expected = (expected + .5 * (diff.square() * mask[:, None]).sum()) / 64 + .001 * alpha.mean()
        torch.testing.assert_close(out['loss_dict']['loss_rec'], expected, rtol=1e-5, atol=1e-4)
    out['loss_dict']['loss'].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)
    print(f"PASS paper={paper} proposals, scale prior, 64/24 particles, compositing, loss and {len(grads)} gradients")
    if paper:
        result = evaluate_validation_voxel(model, [batch], vox.device, config, 0, save_visuals=False)
        assert np.isfinite(result['val_loss_rec'])
        print("PASS validation")


if __name__ == '__main__':
    print(sys.argv[1], torch.cuda.get_device_name(0))
    np.random.seed(42)
    torch.manual_seed(42)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        batch = prepare(root)
        config = json.loads(Path("configs/rgbd_sd_v2_paper.json").read_text())
        config.update(root=str(root / "voxel_cache"), batch_size=1, num_epochs=0)
        check(config, root, batch)
        config.pop("rgb_paper_components")
        config["scale_std"] = .3
        check(config, root, batch)
