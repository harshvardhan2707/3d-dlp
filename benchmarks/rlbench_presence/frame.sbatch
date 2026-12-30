#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000|A6000
#SBATCH --mem=16G
#SBATCH -c 2
#SBATCH -t 00:10:00
#SBATCH -o logs/always_on_view_%j.log
source benchmarks/cloth_ref/env.sh
for encoder in dense sparse; do
    "$CUDA_HOME/bin/python" -u benchmarks/rlbench_presence/export_frame.py "$encoder" always rlbench
done
