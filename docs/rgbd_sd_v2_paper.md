# RGB-D-SD-v2 reproduction settings

The [preset](../configs/rgbd_sd_v2_paper.json) targets the static RGB model in [Appendix A.3](https://arxiv.org/html/2606.19451v1#A1.SS3) and [Tables 12–13](https://arxiv.org/html/2606.19451v1#A7.T13). The exact data and weights behind Table 1 are unknown.

## What changed

[ae89943](https://github.com/Eubooks3003/3d-dlp/commit/ae89943c839da69197d5357e410c63f9c047a612) dropped the argument that passed the configured color weight into the loss. The RGB loss retained its own default of 500. [296733a](https://github.com/Eubooks3003/3d-dlp/commit/296733a3488c53082ec6ed349dceb03125203a93) added division by grid depth. Chroma removes each voxel's channel mean, so equal changes to all three channels leave that term unchanged.

Each entry in `rgb_paper_components` enables one change. Omit the field or use `[]` for the previous model behavior. Use the same geometry cache, split, seed, batch size and update count for ablations. Initialize from scratch because checkpoints contain the prior buffers.

| Entry | Behavior and rationale |
|---|---|
| `proposals` | Standardize Lab and XYZ over occupied voxels, keep up to 4,000 by L*, sample 2,048 with replacement and run five K-means iterations. Reassign retained points as in the repo and weight anchor coordinates by L*. Compute online to avoid stale caches. Use uniform weights for an all-black surface and centered anchors for an empty scene. |
| `scale_prior` | Set the logit-space mean to logit(0.125). Use `scale_std=0.15` with this flag and 0.30 for the previous control. Offset standard deviation is 0.1. The preset uses 64 proposals, 24 foreground slots and one background latent. Gates determine how many slots contribute. |
| `reconstruction` | Eq. 17 sums RGB squared error over the whole grid and adds 500 times summed chroma squared error over occupied voxels. Only the batch is averaged. Removes the extra masked RGB term, depth divisor and alpha regularization. Compare PSNR and IoU across variants since loss scales differ. |
| `compositing` | Bound canonical RGBA before trilinear placement. Normalize gated alpha with epsilon 1e-9, multiply the normalized foreground by clipped coverage and blend the background with the remaining weight. Zero padding gives zero opacity outside a patch. The paper leaves padding unspecified. |

The preset uses Table 13's dataset-specific KL and object weights (0.2 and 0.02) where the text below Eq. 16 describes equal weights. The preset uses 15 epochs. It does not choose the encoder backend.

## Data provenance

[Appendix B.4](https://arxiv.org/html/2606.19451v1#A2.SS4) describes 14 labeled scans. The [released augmentation](../scripts/real_world_augment_dataset.py) splits objects by 2 cm six-neighbor connectivity and keeps components with at least 500 points. It fits the tabletop with 200 RANSAC trials and a 1 cm tolerance, shifts it to the 98th percentile and samples translations within the 2nd–98th percentile footprint with a 5 cm margin. It keeps a 3 mm clearance and checks bounding boxes with a 2 cm margin. After 100 failed attempts it keeps the original object.

The public script translates objects. The paper also mentions scaling and gives no range. Optional `--object-scale-range MIN MAX` samples one uniform isotropic factor per object before placement, preserving orientation. Omit it for the released behavior. The original augmentation count, seed and split could not be confirmed. The local control used 96 arrangements per scan and NumPy seed 42 plus scan number. The released loader shuffles files with seed 42 and splits 80/10/10, so a scan can appear in multiple splits.

The following commands describe that local control with geometric occupancy. Run inside a Slurm allocation from the repository root with a fresh staging directory and cache. Keep separate directories for each augmentation policy.

```bash
set -eu
: "${SLURM_JOB_ID:?Slurm allocation required}" "${RAW_PC:?directory of labeled scans}"
stage=../data/rgbd_sd_v2_paper
for scene in {1..14}; do
    python scripts/real_world_augment_dataset.py --data-dir "$RAW_PC" --scene "$scene" \
        --output-dir "$stage/augmented" --seed "$((42 + scene))" --num-augmentations 96
done
python scripts/preprocess_realworld_voxels.py --root "$stage" --tables --include_augmented \
    --save_occupancy --cache_name ../voxel_cache/rgbd_sd_v2_paper
```

Preprocessing fits the centered scene into the unit cube. The released voxelizer then uses each axis's observed bounds to index the 64³ grid and averages RGB per cell. Point counts supply the binary occupancy mask saved in each metadata file, including black surfaces. Old RGB-only caches lack this information. Pass the mask as `gt_occ_mask` during inference too. Without it, RGB-only inference estimates occupancy from nonzero color. The repository's PSNR and IoU functions keep their original threshold convention.

The training entry point is `python train_dlp_voxel.py -d rgbd_sd_v2_paper` from the repository root inside a compute job. The comparison check in `../benchmarks/aloha_box/check_rgb_paper.sbatch` uses temporary data and zero training epochs.

## Verification

[Slurm job 4253063](../../logs/paper_rgb_4253063.log) passed on one RTX 2080 Ti. The [check](../../benchmarks/aloha_box/check_rgb_paper.py) made six temporary rearrangements of scan 09, using 0.95–1.05 as a test range only. For both encoders it checked the new and previous formulas on one example, finite gradients, and the validation path with the new settings. It also checked black and empty inputs for the proposal module and rejected missing geometry masks. This does not measure reconstruction quality after optimization.

## Optional surface supervision

The shared GROGU runner (`train.py` via `train.sbatch`) accepts two additions to the reconstruction preset. Both default to zero. Enabling either changes the objective relative to Eq. 17.

* `--surface-intensity-weight 4` adds four times the squared energy of the common RGB offset on occupied voxels. A mean channel error of 0.1 contributes 4 × 3 × 0.1² per occupied voxel.
* `--empty-rgb-weight 0.4` adds 0.4 times summed absolute RGB on unoccupied voxels. This penalizes faint predictions that expand the inferred geometry.

For a matched continuation, use `--init-weights` with a weights-only checkpoint from the same preset. It starts a new Adam optimizer, disables warmup, and evaluates the starting weights before updating. Use `--resume` for an interrupted run with saved optimizer state. The `--steps-per-epoch` option caps updates per epoch. Use `--evaluate WEIGHTS --eval-split test` for RGB-D test data. The first and second panels in the preview use the same measured depths. The third panel uses predicted RGB magnitude above 0.25 to select visible voxels.

On the 134-example RGB-D validation split, 45 updates from epoch 15 gave 12.81 dB / .300 IoU with the original loss, 13.90 / .369 with weights 4 and 0.4, and 14.95 / .314 with weights 12 and 0.4. The higher intensity weight favors surface appearance at the cost of precision. These are short single-seed fine-tunes.

## Separate occupancy (voxel loss)

`train.py ... --voxel-loss` lets each particle and the background predict occupancy apart from RGB. The original objective stores empty voxels as black, so an uncertain surface is fitted with a dark color. With this option, occupancy gets a binary cross-entropy loss on every voxel and RGB gets an L1 loss (weight 4) on occupied voxels only. It follows the voxel loss of arXiv 2611.04492, and replaces the `reconstruction` and `compositing` components. RGB is meaningless where `occ` is low, so show or score voxels with `occ` of at least 0.3. Checkpoints trained without the option cannot be loaded with it.

In 2,000-update ALOHA trainings (4,000 frames, original RGB objective, always-on particles, 200 validation frames, best cutoff for each model), occupancy IoU rose from .368 to .469, squared RGB error on observed surfaces fell from .056 to .012, and on the gripper from .042 to .018. A second seed of the original objective gave .371, .057 and .042. The voxel-loss gain has not been measured with this runner's proposal and scale-prior settings, or on the RGB-D and RLBench presets.
