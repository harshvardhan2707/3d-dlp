#!/bin/bash
#SBATCH -p all
#SBATCH --array=0-1
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:15:00
#SBATCH -o logs/task_overlay_%A_%a.log
set -euo pipefail
cd /grogu/user/haditya/SPARSECONV_SPEEDUP_CHECK
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
datasets=(rlbench aloha)
/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/bin/python benchmarks/rlbench_presence/render_clips.py "${datasets[$SLURM_ARRAY_TASK_ID]}"
