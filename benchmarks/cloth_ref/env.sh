set -euo pipefail
cd /grogu/user/haditya/SPARSECONV_SPEEDUP_CHECK
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != grogu ]]
export CUDA_HOME=/grogu/user/haditya/oc-hybrid-runtime/envs/hybrid
export PATH="$CUDA_HOME/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_MODE=disabled MPLBACKEND=Agg MPLCONFIGDIR="$PWD/runs/cloth_ref/mpl_$SLURM_JOB_ID" PYTORCH_ALLOC_CONF=expandable_segments:True
echo "Job $SLURM_JOB_ID on $(hostname -s) at $(date -Is)"
