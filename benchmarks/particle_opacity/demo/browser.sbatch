#!/bin/bash
#SBATCH -p all
#SBATCH --exclude=grogu-1-20,grogu-3-20,grogu-2-20,grogu-3-30,grogu-1-15,grogu-2-15
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH -t 00:05:00
#SBATCH -o logs/demo_browser_%A_%a.log
# Opens the page in headless Chrome. usage: sbatch --array=0-N browser.sbatch "WIDTH,HEIGHT PAGE NAME"...
source benchmarks/cloth_ref/env.sh
runs=("$@")
read -r size page name <<< "${runs[$SLURM_ARRAY_TASK_ID]}"
out=$PWD/runs/particle_opacity4k/demo/shots; mkdir -p "$out"
chrome=/grogu/user/haditya/headless-chrome/chrome-headless-shell-linux64/chrome-headless-shell
port=$((20000 + SLURM_JOB_ID % 20000))
python -m http.server $port --bind 127.0.0.1 --directory runs/particle_opacity4k/demo/site > /dev/null 2>&1 &
server=$!
sleep 1
ready="document.getElementById('wait')?.hidden"
if [[ $page == test* ]]; then
  cp benchmarks/particle_opacity/demo/test.html runs/particle_opacity4k/demo/site/test.html
  ready="/DONE|FAILED/.test(document.getElementById('log')?.textContent)"
fi
node=$(ls -t /grogu/user/haditya/.vscode-server/cli/servers/*/server/node | head -1)
"$node" benchmarks/particle_opacity/demo/drive.js "$chrome" "http://127.0.0.1:$port/$page" ${size/,/ } "$out/$name.png" "$ready" || true
kill $server
