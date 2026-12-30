#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint="rtx6000|rtx3090|A5000"
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15,grogu-4-18,grogu-2-5
#SBATCH -c 2
#SBATCH --mem=20G
#SBATCH -t 00:25:00
#SBATCH -o logs/check_paper_%j.log
source benchmarks/cloth_ref/env.sh
# usage: sbatch check_paper.sbatch check | train
P="$CUDA_HOME/bin/python"
if [[ $1 == check ]]; then
  "$P" -u benchmarks/paper_runs/check_paper.py
else
  "$P" -u benchmarks/paper_runs/long_run.py "smoke_paper_$SLURM_JOB_ID" --data stack --method original --code paper --updates 24
  "$P" -u benchmarks/paper_runs/long_eval.py stack "smoke_paper_$SLURM_JOB_ID"
fi
