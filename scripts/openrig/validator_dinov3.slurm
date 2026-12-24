#!/bin/bash
# #258's second-pass validator, method unchanged, on the DINOv3 one-epoch detections of #107.
# Task 0-2: seeds 42, 1, 2 (committed caches docs/data/dinov3_107/caches). Task 3: the released model on
# two splits, a control that this environment reproduces the committed validator scores.
# Each task works in its own copy of the repo's scripts, because #258's scripts read analysis_out/op_cache.
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=or_valid
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=g3110
#SBATCH --constraint=l40s|l40|a40|a100
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/logs/valid_%A_%a.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223/openrig; T=$SLURM_ARRAY_TASK_ID
NAME=$(echo s42 s1 s2 rel | cut -d' ' -f$((T + 1))); SRC=$(echo a1_e1 a1s1_e1 a1s2_e1 none | cut -d' ' -f$((T + 1)))
W=$O/valid/$NAME
if [ ! -f "$W/.ready" ]; then
    rm -rf "$W"; mkdir -p "$W/analysis_out/op_cache"
    cp -r "$O/repo/rampnet" "$O/repo/scripts" "$W/"
    mkdir "$W/benchmark"
    for s in "$O"/repo/benchmark/*/; do
        b=$(basename "$s"); mkdir -p "$W/benchmark/$b"
        find "$s" -maxdepth 1 -type f -exec cp {} "$W/benchmark/$b/" \;
    done
    cp "$O"/repo/benchmark/*.json "$W/benchmark/"; cp -r "$O/repo/manual_labels" "$W/"
    cp "$O"/repo/analysis_out/op_cache/*.json "$W/analysis_out/op_cache/"
    [ "$SRC" = none ] || cp "$O"/repo/docs/data/dinov3_107/caches/$SRC/*.json "$W/analysis_out/op_cache/"
    for s in annapolis bayonne bend budapest_district5 clovis gainesville juneau laurens_gsv laurens_mapillary \
             manual_gold morgantown paterson richmond sao_paulo; do
        ln -s "/gscratch/makelab/jonf/rampnet_benchmark/$s/panos" "$W/benchmark/$s/panos"
    done
    touch "$W/.ready"
fi
export HF_HOME=$O/hf
source $O/repo/scripts/openrig/local_env.sh
cd "$W"
SPLITS=(sao_paulo laurens_mapillary bayonne juneau budapest_district5 annapolis bend clovis gainesville laurens_gsv morgantown paterson richmond manual_gold)
[ "$NAME" = rel ] && SPLITS=(sao_paulo laurens_mapillary)
"$PY" scripts/analysis/verifier_candidates_258.py --splits "${SPLITS[@]}" > cand.log 2>&1 || { tail -5 cand.log; exit 1; }
"$PY" -u scripts/analysis/validator_score_258.py --panos-root /gscratch/makelab/jonf/rampnet_benchmark \
    --dav2-dir $O/Depth-Anything-V2 --dav2-ckpt /gscratch/scrubbed/jfroehli/mono-depth-265/ckpt/depth_anything_v2_metric_vkitti_vitb.pth \
    --splits "${SPLITS[@]}"
echo DONE $NAME
