#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=A6000|A5000|rtx3090|rtx6000
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15,grogu-4-18
#SBATCH -c 6
#SBATCH --mem=40G
#SBATCH -t 00:30:00
#SBATCH -o logs/world_sim_%A_%a.log
# usage: sbatch [--array=0-N] run.sbatch "SCRIPT OPTIONS"...   (one line per task, paths relative to the workspace)
source benchmarks/cloth_ref/env.sh
# gsplat compiles against this toolchain and reuses the build cached by the earlier hybrid experiments.
export CC="$CUDA_HOME/bin/x86_64-conda-linux-gnu-cc" CXX="$CUDA_HOME/bin/x86_64-conda-linux-gnu-c++"
export TORCH_EXTENSIONS_DIR=/grogu/user/haditya/oc-hybrid-runtime/cache/torch-extensions
runs=("$@")
read -r -a options <<< "${runs[${SLURM_ARRAY_TASK_ID:-0}]}"
/grogu/user/haditya/oc-hybrid-runtime/envs/hybrid/bin/python -u "${options[@]}" 2>&1 | while IFS= read -r l; do echo "$(date +%T) $l"; done
