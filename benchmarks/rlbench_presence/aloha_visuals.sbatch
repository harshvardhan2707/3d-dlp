#!/bin/bash
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtx6000|A6000|A5000
#SBATCH -c 2
#SBATCH --mem=14G
#SBATCH -t 00:25:00
#SBATCH -o logs/aloha24_visuals_%j.log
source benchmarks/cloth_ref/env.sh
stage=${1:?expected preview or final}
for backend in dense sparse; do
    "$CUDA_HOME/bin/python" -u benchmarks/rlbench_presence/task_clips.py "$backend" always aloha "$stage"
done
dlp=/grogu/user/haditya/oc-hybrid-runtime/envs/dlp/bin/python
"$dlp" benchmarks/rlbench_presence/render_clips.py aloha "$stage"
"$dlp" benchmarks/rlbench_presence/aloha_page.py "$stage"
