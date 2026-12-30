#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH -c 3
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15,grogu-4-18,grogu-2-5
#SBATCH -o logs/stack_render_%A_%a.log
# usage: sbatch --array=0-4 stack_render.sbatch 5 [FRAMES_PER_DEMO]
set -euo pipefail
cd /grogu/user/haditya/SPARSECONV_SPEEDUP_CHECK
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != grogu ]]
R=/grogu/user/haditya/oc-hybrid-runtime
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="${CUDA_VISIBLE_DEVICES%%,*}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 XDG_CACHE_HOME="$R/cache" MPLCONFIGDIR="$R/cache/matplotlib" NUMBA_CACHE_DIR="$R/cache/numba"
"$R/envs/render/bin/python" -u benchmarks/paper_runs/stack_render.py "$SLURM_ARRAY_TASK_ID" "$@"
