#!/bin/bash
# Low-floor peaks on the harvest panos (see harvest_infer.py). One GPU per array task, free, resumable.
#   cd /gscratch/scrubbed/jfroehli/overnight_1223/openrig/repo && sbatch --array=0-7 scripts/openrig/harvest_infer.slurm
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=or_infer
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=g3110
#SBATCH --constraint=l40s|l40|a40|a100
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/logs/infer_%A_%a.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223/openrig
source $O/repo/scripts/openrig/local_env.sh
cd $O/repo
M=/gscratch/makelab/jonf
"$PY" scripts/openrig/harvest_infer.py --panos $O/panos.jsonl \
  --roots scaled=$M/crosswalk_harvest/store_scaled/train/store,pilot=/gscratch/scrubbed/jfroehli/mly_harvest/train/store \
  --ckpt s42=$O/init/dinov3_s42.pth --ckpt s1=$O/init/dinov3_s1.pth --ckpt s2=$O/init/dinov3_s2.pth \
  --ckpt rel=/gscratch/scrubbed/jfroehli/aug82/released_rampnet_state_dict.pth \
  --out $O/peaks --shard $SLURM_ARRAY_TASK_ID --n-shards ${N_SHARDS:-8} ${LIMIT:+--limit $LIMIT}
