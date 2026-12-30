#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15,grogu-4-18,grogu-2-5
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 23:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/long_%A_%a.log
# usage: sbatch [--array=0-N] long.sbatch "SCRIPT.py OPTIONS"...   (one line per task; queues itself again when time runs out)
source benchmarks/cloth_ref/env.sh
runs=("$@")
read -r -a options <<< "${runs[${SLURM_ARRAY_TASK_ID:-0}]}"
export SLURM_JOB_END_TIME="${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}" -o %e)" +%s)}"
code=0
"$CUDA_HOME/bin/python" -u benchmarks/paper_runs/"${options[0]}" "${options[@]:1}" || code=$?
if [[ $code == 75 ]]; then
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
exit "$code"
