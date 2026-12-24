#!/bin/bash
# One openrig fine-tune: ARM (T treatment | C control) x SEED (42 | 1 | 2), from that seed's one-epoch
# DINOv3 RampNet. 2 GPUs, global batch 16, resumable, everything on scrubbed. Free ckpt partition.
#   sbatch --export=ALL,ARM=T,SEED=42 scripts/openrig/train.slurm
# A finished run exits at once (final_step file present), so resubmitting is always safe.
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=or_train
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=9:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=g3110
#SBATCH --constraint=l40s|l40|a40|a100|h200
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/logs/train_%x_%j.log
set -euo pipefail
: "${ARM:?T or C}" "${SEED:?42, 1 or 2}"
STEPS=${STEPS:-1500}; LR=${LR:-1e-5}; CKPT_EVERY=${CKPT_EVERY:-800}; TAG=${TAG:-}
O=/gscratch/scrubbed/jfroehli/overnight_1223/openrig
RUN=$O/runs/${ARM}_s${SEED}${TAG}; ROOT=${ROOT:-$O/roots/$ARM}
mkdir -p "$RUN"; cd "$RUN"
[ -f "checkpoints/final_step_$STEPS.pth" ] && { echo "already finished"; exit 0; }
(cd "$O/roots" && sha256sum -c --quiet "$ARM.ids.sha256") || { echo "FATAL: id list hash" >&2; exit 1; }
N=$(ls "$ROOT/train" | grep -c '\.json$'); WANT=$(wc -l < "$O/roots/$ARM.ids")
[ "$N" -eq "$WANT" ] || { echo "FATAL: $N of $WANT training panos staged in $ROOT" >&2; exit 1; }
source $O/repo/scripts/openrig/local_env.sh
export OMP_NUM_THREADS=4
"$PY" -m torch.distributed.run --standalone --nproc_per_node=2 $O/repo/scripts/openrig/train_atomic.py \
    --data-root "$ROOT" --backbone convnext_base.dinov3_lvd1689m --preset finetune --lr "$LR" \
    --init-weights "$O/init/dinov3_s$SEED.pth" --seed "$SEED" --epochs 50 --max-steps "$STEPS" \
    --grad-accum 8 --trim-epoch-to-accum --loss-mask --mask-norm pixels \
    --checkpoint-interval-steps "$CKPT_EVERY" --checkpoint-dir checkpoints 2>&1 | tr '\r' '\n' | grep -v "it/s" || true
[ -f "checkpoints/final_step_$STEPS.pth" ] || { echo "no final model: failing so Slurm shows it" >&2; exit 1; }
sha256sum "checkpoints/final_step_$STEPS.pth"
rm -f latest_checkpoint.pth
