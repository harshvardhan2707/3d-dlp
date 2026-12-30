#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000
#SBATCH --exclude=grogu-1-20
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/opacity_fit_%x_%j.log
# usage: sbatch -J NAME fit.sbatch NAME [fit.py options]
source benchmarks/cloth_ref/env.sh
resume=()
(( ${SLURM_RESTART_COUNT:-0} > 0 )) && resume=(--resume)
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/fit.py "$@" "${resume[@]}"
