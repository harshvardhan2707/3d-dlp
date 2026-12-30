#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 00:15:00
#SBATCH -o logs/opacity_checkrtx_%A_%a.log
source benchmarks/cloth_ref/env.sh
checks=("trainer dense fast" "trainer sparse fast" "bounded dense fast" "bounded sparse fast")
read -r -a args <<< "${checks[$SLURM_ARRAY_TASK_ID]}"
"$CUDA_HOME/bin/python" -u benchmarks/particle_opacity/check.py "${args[@]}"
