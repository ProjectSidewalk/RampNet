#!/bin/bash
# GSV replay subset: 28 of 128 train shards, about 33,000 panos and 70 GB, on scrubbed. CPU only, free, resumable.
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=or_replay
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/logs/replay_%j.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223/openrig
export HF_HOME=/scr/$USER/or_hf_$SLURM_JOB_ID; mkdir -p "$HF_HOME"
source $O/repo/scripts/openrig/local_env.sh
export HF_HUB_OFFLINE=0
trap 'rm -rf "$LOCAL_ENV_DIR" "$HF_HOME" /scr/$USER/or_replay_$SLURM_JOB_ID' EXIT
"$PY" $O/repo/scripts/openrig/fetch_replay.py --out $O/replay --scratch /scr/$USER/or_replay_$SLURM_JOB_ID
