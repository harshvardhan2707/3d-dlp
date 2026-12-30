"""MimicGen Stack D0: render the recorded simulator states and voxelize them, with one object label per voxel.

usage: stack_render.py SHARD SHARDS [FRAMES_PER_DEMO]      (writes data/mimicgen_stack/shard_K.npz)

Follows the 3D-DLP scripts mimicgen_ply_all_tasks.py and preprocess_mimicgen_voxels.py: first 50 demos, agentview + sideview at 256x256,
workspace crop MIMICGEN_CROP_BOUNDS, average RGB in 64^3, voxel = floor((p-low)/span*63). Camera geometry comes from the simulator itself.
"""
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import mimicgen  # Registers the environments.
import robosuite
from robosuite import macros
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix, get_real_depth_map

assert os.environ.get('SLURM_JOB_ID')
shard, shards = int(sys.argv[1]), int(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
root = Path(__file__).resolve().parents[2]
folder = root/'data/mimicgen_stack'
CAMS, SIZE, DEMOS = ('agentview', 'sideview'), 256, 50
LOW, HIGH = np.array([-.7, -.5, -.2]), np.array([.9, .5, 2.5])
LABELS = ('table', 'robot', 'gripper', 'cubeA', 'cubeB')

with h5py.File(folder/'stack_d0.hdf5') as f:
    meta = json.loads(f['data'].attrs['env_args'])
    demos = sorted(f['data'], key=lambda k: int(k.split('_')[1]))[:DEMOS]
    kwargs = dict(meta['env_kwargs'], render_gpu_device_id=int(os.environ['MUJOCO_EGL_DEVICE_ID']), camera_names=list(CAMS), camera_depths=True,
                  camera_segmentations='instance', camera_heights=SIZE, camera_widths=SIZE, reward_shaping=False,
                  has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True)
    env = robosuite.make(meta['env_name'], **kwargs)
    flip = macros.IMAGE_CONVENTION == 'opengl'
    offsets, ids, colors, labels, keys = [0], [], [], [], []
    for demo in demos[shard::shards]:
        ep = f['data'][demo]
        states = ep['states'][()]
        env.reset()
        env.reset_from_xml_string(env.edit_model_xml(ep.attrs['model_file']))
        env.sim.reset()
        names = list(env.model.instances_to_ids)
        kind = np.zeros(len(names)+1, int)  # The simulator returns 0 for table and surroundings, i+1 for instance i.
        for i, n in enumerate(names):
            low = n.lower()
            kind[i+1] = 3 if 'cubea' in low else 4 if 'cubeb' in low else 2 if 'gripper' in low else 1 if 'robot' in low or 'panda' in low else 0
        if demo == demos[shard]:
            print(meta['env_name'], names, kind.tolist(), 'convention', macros.IMAGE_CONVENTION, flush=True)
        assert set(kind[1:]) >= {1, 2, 3, 4}, names
        for t in range(len(states))[:limit]:
            env.sim.set_state_from_flattened(states[t])
            env.sim.forward()
            obs = env._get_observations(force_update=True)
            points, rgb, kinds = [], [], []
            for c in CAMS:
                image, depth, seg = obs[c+'_image'], obs[c+'_depth'][..., 0], obs[c+'_segmentation_instance'][..., 0]
                if flip:
                    image, depth, seg = image[::-1], depth[::-1], seg[::-1]
                depth = get_real_depth_map(env.sim, depth)
                K, T = get_camera_intrinsic_matrix(env.sim, c, SIZE, SIZE), get_camera_extrinsic_matrix(env.sim, c)
                yy, xx = np.mgrid[:SIZE, :SIZE]
                local = np.stack([(xx-K[0, 2])*depth/K[0, 0], (yy-K[1, 2])*depth/K[1, 1], depth], -1).reshape(-1, 3)
                points.append(local@T[:3, :3].T+T[:3, 3])
                rgb.append(image.reshape(-1, 3)/255.)
                kinds.append(kind[seg.reshape(-1).astype(int)])
            points, rgb, kinds = np.concatenate(points), np.concatenate(rgb), np.concatenate(kinds)
            keep = np.isfinite(points).all(1) & (points >= LOW).all(1) & (points <= HIGH).all(1)
            i = np.floor((points[keep]-LOW)/(HIGH-LOW)*63).clip(0, 63).astype(np.int64)
            v, back = np.unique(i[:, 0]+64*i[:, 1]+4096*i[:, 2], return_inverse=True)
            back = back.reshape(-1)
            n = np.bincount(back)
            ids.append(v.astype(np.int32))
            colors.append(np.stack([np.bincount(back, rgb[keep][:, k])/n for k in range(3)], 1).astype(np.float16))
            votes = np.stack([np.bincount(back, kinds[keep] == k, len(v)) for k in range(len(LABELS))], 1)
            labels.append(votes.argmax(1).astype(np.int8))
            offsets.append(offsets[-1]+len(v))
            keys.append((int(demo.split('_')[1]), t))
        print(demo, len(states), 'frames, last has', len(v), 'voxels, labels', np.bincount(labels[-1], minlength=5).tolist(), flush=True)
np.savez(folder/f'shard_{shard}{"_probe" if limit else ""}.npz', offsets=np.array(offsets), ids=np.concatenate(ids), colors=np.concatenate(colors),
         labels=np.concatenate(labels), keys=np.array(keys), names=np.array(LABELS))
print('DONE', len(keys), 'frames', flush=True)
env.close()
