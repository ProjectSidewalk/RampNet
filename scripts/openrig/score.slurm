#!/bin/bash
# Score the finished openrig checkpoints on all 14 splits, one GPU per array task (task = one label).
# Submitted with --dependency=afterany on the training jobs; a label with no checkpoint is skipped.
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=or_score
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=g3110
#SBATCH --constraint=l40s|l40|a40|a100
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/logs/score_%A_%a.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223/openrig; STEPS=${STEPS:-1500}
LABELS=(T_s42 C_s42 T_s1 C_s1 T_s2 C_s2); L=${LABELS[$SLURM_ARRAY_TASK_ID]}
CK=$O/runs/$L/checkpoints/final_step_$STEPS.pth
[ -f "$CK" ] || { echo "no $CK: nothing to score"; exit 0; }
source $O/repo/scripts/openrig/local_env.sh
cd $O/repo
for s in annapolis bayonne bend budapest_district5 clovis gainesville juneau laurens_gsv laurens_mapillary \
         manual_gold morgantown paterson richmond sao_paulo; do
    [ -e "benchmark/$s/panos" ] || ln -s "/gscratch/makelab/jonf/rampnet_benchmark/$s/panos" "benchmark/$s/panos" 2>/dev/null || true
done
export RAMPNET_BACKBONE=convnext_base.dinov3_lvd1689m
"$PY" scripts/analysis/operating_point_curve.py extract --checkpoint "$CK" --model-label "openrig_$L" \
    --cities laurens_mapillary,bayonne,juneau,sao_paulo,budapest_district5,annapolis,bend,clovis,gainesville,laurens_gsv,morgantown,paterson,richmond,manual_gold \
    --score-floor 0.05 --min-distance 10 --cache "$O/scores/$L"
ls "$O/scores/$L" | wc -l
