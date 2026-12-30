# Experiments: every model and run, in plain words

Goal: a particle encoder whose latents are good enough to build **particle-latent dynamics models** on. A model has to
do well on four things together, not on one of them:

1. **Reconstruction**: does the drawn scene match the input, also for small objects above the table?
2. **Decomposition**: do particles hold the objects and the background hold the table, with objects kept apart?
3. **Control**: when an object's particles are moved, does the object move and leave nothing behind?
4. **Tracking**: does a particle stay on the same object over time?

This file lists code and settings only. Results, checkpoints and data are not in this repository.

## Models

Each model adds something to the one it is based on. "Folder" is the name used in the scripts and output folders.

| Name | Folder | What it is |
|---|---|---|
| Original | `base_learned` (ALOHA), `original` (RLBench) | The released 3D-DLP model and loss. Particles can switch off |
| Original, all particles on | `base` (ALOHA) | The same, but no particle may switch off. This is not the released setup |
| Separate occupancy | `voxel_learned` (ALOHA), `base` (RLBench, despite the name) | Predicts "is this voxel filled" separately from its color. Color is only trained on filled voxels. `voxel` is the version with all particles kept on |
| Background kept at the table | `table` | Separate occupancy + the background may not see or draw anything above the table |
| Sharp particle edges | `table_bounded` | Background kept at the table + a particle's opacity ends at the edge of its box |
| True transparency | `honest` | Sharp particle edges + a faint particle is really drawn faint. The released code rescales it to full strength; the paper's formula does not |
| Hard background limit | `honest_block` | True transparency + the background is cut off above the table instead of only penalized |
| Small objects count more | `lift` | True transparency + filled voxels above the table count 5 times in the loss |
| Small objects count more, tighter table | `lift_low` | The same + the background limit sits right at table height instead of 3 voxels above it (RLBench only) |

`_seed` at the end of a folder means the same model trained again with another random seed.

## Short comparison runs (`particle_opacity/screen.py`)

2,000 updates, 4,000 training frames, batch 8, 24 particles. Both datasets use the same 8.35M-parameter network, not the
larger released RLBench preset.

- **ALOHA robot scenes**: all models above except `lift_low`, plus earlier loss and learning-rate variants
  (`base_bright`, `base_lr3`, `base_wide`, `voxel`, `voxel_render`, `voxel_particle`, `voxel_wide`, ...).
- **RLBench**: Separate occupancy, True transparency, and both "small objects count more" models, two seeds each.
  The original model has two seeds as well (`original`, `original_seed`).

Checks on the trained models, without more training: `edit.py` (move an object), `decomposition.py` (who holds what),
`stability.py` and `tracking_report.py` (tracking), `released_metrics.py` (PSNR and IoU with the released functions), `speed.py` and `timing.py` (speed).

**These short runs are preliminary.** The shared network uses a particle box of 1/8 of the scene (`anchor_s` 0.125), which the
paper uses for its RGB-D data. The authors' RLBench config and the paper's default use 1/4, and the paper's own ablation
finds 1/8 much worse on MimicGen Stack (11.75 against 20.15 dB). They compare our changes with the released model under equal settings, but
they do not show an improvement over the published RLBench setup.

## What "original" means

`paper_runs/long_run.py --method original` builds the model with the released trainer's own construction code and uses the released
model and loss from commit `c1e90ab`, without edits. Every run saves the SHA-256 of the model files it loaded. What is ours around it:

- the training loop (same optimizer, learning rate and warmup; batch 32 on Stack is computed in parts of 8, and the model has no batch normalization)
- the faster paste (`check_fast.py`: same loss, colors within 2e-6, gradients within 5e-5)
- the data preparation described below
- settings from the authors' `mimicgen_rgb.json`; batch 32 and 50 epochs on Stack follow the paper

The released code is not identical to the paper's equations. Its reconstruction loss is divided by the grid depth (64) and has an
extra term on filled voxels, and its blending and K-means proposals differ. Our run of the released code scores 17.1 dB on Stack; the paper reports 20.15 dB.

### The commit closest to the paper: `a8eabc3`

| | Paper | `a8eabc3` (Jan 26, 2026) | Release `c1e90ab` |
|---|---|---|---|
| Proposals cluster | Lab color and position | same | same (color only from `ae89943`, Jan 26, to `91eecef`, Apr 18) |
| Voxels kept / sampled / iterations | 4,000 / 2,048 / 5 | same | 80,000 / 50,000 / 30 |
| Reconstruction loss divided by 64 | no | no | yes, since `296733a`, Mar 26 |
| Extra loss on filled voxels (weight 0.5) | not mentioned | yes | yes |
| Extra loss per particle (weight 0.05) | not mentioned | yes | no |
| "SSM" and "SSM Raw" ablation options | Table 3 | yes | no |
| Stack config | batch 32, 50 demos | batch 32, 200 demos | no Stack config (removed in `12d7706`, Jun 9) |

`long_run.py --method original --code paper` trains this commit with its own Stack config, on our 50 demos and for 50 epochs.

Our model also uses knowledge the original does not get: it takes the fullest height level as the table.

## Longer runs on the paper's datasets (`paper_runs/long_run.py`)

The original model and ours get the same network (23.1M parameters), frames, starting weights, optimizer and budget.

| Data | Frames | Budget | Original model | Our model |
|---|---|---|---|---|
| MimicGen Stack D0 | 4,408 (40 demos; 5 + 5 held out) | 50 epochs = 6,850 updates, batch 32 | 3 seeds, and 3 more with KL weight 0.2 (`--beta-kl 0.2`) | 3 seeds |
| GenericShapes | 32,000 scenes | 20 epochs = 40,000 updates, batch 16 | 2 seeds, one of them trained earlier | 1 seed |

"Our model" is "Small objects count more, tighter table": `--lift 5`, with `--margin 0 --level 0` on Stack and `--margin 1 --level 1`
on GenericShapes, whose table surface is one voxel uneven.
`long_eval.py` scores both models with the same script on held-out scenes with object labels.

Differences from the paper: the Stack voxels come from our own rendering of the recorded simulator states
(`stack_render.py`), not from the authors' point-cloud scripts. Cameras, crop, resolution and voxel formula follow theirs.
Particle pasting uses the faster version from the `fast-paste` branch, which gives the same output.

## Simulator (`world_sim/`)

A small voxel dynamics model trained with the 3D World Simulator code, to see how that approach behaves before
replacing its voxel latents with particles. It does not use particles yet.

## Running it

The scripts expect this folder at `benchmarks/` in a workspace that also holds `data/`, `runs/` and a frozen copy of release
`c1e90ab` in `runs/gs_ref/source/dense`. Paths and Slurm settings are for our cluster. The configuration that `long_run.py` reads
from `data/gs_ref/repro_gs.json` is copied here as `paper_runs/repro_gs.json`.
