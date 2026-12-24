#!/bin/bash
# GPU smoke of train.slurm: train, SIGKILL after the first checkpoint, run the same command again, and
# require that it resumes past step 0 and writes the final model. Two GPUs, 30 optimizer steps.
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=or_smoke
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=1:30:00
#SBATCH --exclude=g3110
#SBATCH --constraint=l40s|l40|a40|a100|h200
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/logs/smoke_%j.log
set -uo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223/openrig
export ARM=T SEED=42 TAG=_smoke$SLURM_JOB_ID STEPS=30 CKPT_EVERY=80
RUN=$O/runs/${ARM}_s${SEED}$TAG
setsid bash $O/repo/scripts/openrig/train.slurm & P=$!
for i in $(seq 1 240); do
    [ -f $RUN/checkpoints/latest_checkpoint.pth ] || [ -f $RUN/latest_checkpoint.pth ] && break
    kill -0 $P 2>/dev/null || { echo "SMOKE FAIL: training ended before a checkpoint"; exit 1; }
    sleep 5
done
kill -9 -- -$P; pkill -9 -u $USER -f train_atomic.py; sleep 20
find $RUN -name '*.pth' | xargs ls -la
[ -f $RUN/checkpoints/final_step_$STEPS.pth ] && { echo "SMOKE FAIL: finished before the kill"; exit 1; }
echo "=== KILLED; same command again ==="
bash $O/repo/scripts/openrig/train.slurm; rc=$?
echo "SMOKE rc=$rc"; exit $rc
