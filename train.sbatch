#!/bin/bash
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx2080ti|A6000|A5000|rtx3090|3080ti|rtx6000
#SBATCH --exclude=grogu-3-30,grogu-3-20,grogu-1-20,grogu-2-5,grogu-2-15
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=../logs/dlp_%j.log
#SBATCH --open-mode=append
set -euo pipefail
cd /grogu/user/haditya/SPARSECONV_SPEEDUP_CHECK/3d-dlp
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != grogu ]]
export CUDA_HOME=/grogu/user/haditya/oc-hybrid-runtime/envs/hybrid
export PATH="$CUDA_HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_MODE=disabled MPLBACKEND=Agg MPLCONFIGDIR="/tmp/mpl_$SLURM_JOB_ID"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/../runs/cloth_tuning/emeans/deps${PYTHONPATH:+:$PYTHONPATH}"
python -u train.py "$@"
