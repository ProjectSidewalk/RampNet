#!/bin/bash
# X1-lite submission (RampNet #107 write-up plan v2, step A4), 2026-12-09.
# Copies the as-run settings of the 2026-11-24 seed scoring jobs 43517395/43517396
# (sacct SubmitLine: sbatch --parsable -p ckpt-all --job-name=d107_sv_s<i> --export=ALL
#  --output=.../score/logs/%x_%j.out --error=.../score/logs/%x_%j.err
#  scripts/analysis/control263_score.slurm, from the clone root; env: RAMPNET_ENV=sidewalkcv2,
#  CKPTS=/gscratch/makelab/jonf/seedvar, LABEL_PREFIX=seedvar_, ENV_TAR=/nonexistent)
# and changes only SPLITS (nine pre-#132 splits, set in the submit environment, never through
# --export) and OUT (score/caches_x1lite). Run from a clone at bbbe0242.
set -eu
REPO=/gscratch/scrubbed/jfroehli/RampNet107_x1lite
S=/gscratch/makelab/jonf/rampnet_dinov3_107/score
cd "$REPO"
test "$(git rev-parse HEAD)" = bbbe0242f7c5e61460befb3a8e0213e001009136
test -f "$S/x1lite/PASS_RULE.txt"
export RAMPNET_ENV=/gscratch/makelab/jonf/envs/sidewalkcv2
export CKPTS=/gscratch/makelab/jonf/seedvar
export LABEL_PREFIX=seedvar_
export ENV_TAR=/nonexistent
export OUT=$S/caches_x1lite
export SPLITS=annapolis,bend,clovis,gainesville,manual_gold,morgantown,paterson,richmond,sao_paulo
ids=""
for i in 1 2; do
    id=$(LABELS=rampnet_s${i}_best sbatch --parsable -p ckpt-all --job-name=d107_x1_s$i --export=ALL \
        --output=$S/logs/%x_%j.out --error=$S/logs/%x_%j.err \
        scripts/analysis/control263_score.slurm)
    ids="$ids s$i=$id"
done
echo "$(date -Is) X1-lite (9 pre-#132 splits, OUT=caches_x1lite, repo bbbe0242 at $REPO, pass rule x1lite/PASS_RULE.txt sha256 $(sha256sum $S/x1lite/PASS_RULE.txt | cut -c1-16)):$ids" | tee -a "$S/jobs.txt" "$S/x1lite/jobs_x1lite.txt"
