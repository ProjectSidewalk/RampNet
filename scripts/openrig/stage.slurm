#!/bin/bash
# CPU: build the two training roots (symlinks) from replay + labels. Safe to re-run.
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=or_stage
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/logs/stage_%j.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223/openrig
/gscratch/makelab/jonf/envs/sidewalkcv2/bin/python -B $O/repo/scripts/openrig/build_roots.py --replay $O/replay/train \
  --labels $O/labels.jsonl --never $O/never.txt --out $O/roots --draws 24000 --share 0.5 \
  --stores scaled=/gscratch/makelab/jonf/crosswalk_harvest/store_scaled/train/store,pilot=/gscratch/scrubbed/jfroehli/mly_harvest/train/store
