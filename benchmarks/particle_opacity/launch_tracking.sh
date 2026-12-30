#!/bin/bash
# Tracking without training on the two C models. Shard honest_0 already ran as part of the short checks. Only submits.
cd /grogu/user/haditya/SPARSECONV_SPEEDUP_CHECK
B=benchmarks/particle_opacity
t=$(sbatch --parsable --array=0-4 -t 00:20:00 $B/rl.sbatch "stability.py honest 1 3" "stability.py honest 2 3" "stability.py honest_seed 0 3" "stability.py honest_seed 1 3" "stability.py honest_seed 2 3")
echo "tracks $t report $(sbatch --parsable --dependency=afterok:$t -t 00:15:00 $B/rl.sbatch "tracking_report.py honest honest_seed")"
