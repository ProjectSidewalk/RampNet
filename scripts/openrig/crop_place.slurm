#!/bin/bash
# Stage 1 crop-model placements on the harvest panos (crop_place.py). One GPU per task, free, resumable.
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=or_crop
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=g3110
#SBATCH --constraint=l40s|l40|a40|a100
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/logs/crop_%A_%a.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223/openrig
source $O/repo/scripts/openrig/local_env.sh
cd $O/repo
"$PY" scripts/openrig/crop_place.py --jobs $O/${JOBS:-crop_jobs.jsonl} \
  --roots scaled=/gscratch/makelab/jonf/crosswalk_harvest/store_scaled/train/store,pilot=/gscratch/scrubbed/jfroehli/mly_harvest/train/store \
  --ckpt $O/init/crop_round2.pth --out $O/${OUT:-crops} --shard $SLURM_ARRAY_TASK_ID --n-shards ${N_SHARDS:-2} ${LIMIT:+--limit $LIMIT}
