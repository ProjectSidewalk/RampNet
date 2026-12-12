#!/bin/bash
# Crosswalk arm B (root_v4rB = root_v4 + rig-static negatives, S8_MERGED_PLAN draft 2) inference on klone, one job per model and pano set.
# Every seed: val+test, the 175 missed-crosswalk panos (Juneau marks + confirmed-empty panos: recall and guard 6), the
# fresh Juneau draw. Seed 1 also: the Seattle/Laurens confirmation draw, the PS-label probe and Columbia brick.
# (b') is skipped: its 4096 panos were purged from scrubbed and are only in the makelab2 archive.
# Usage (from the RampNet_yaw checkout (no --yaw-shift: EXTRA_ARGS unset at training)): bash scripts/analysis/stage1_crosswalk_sdot_274/armb_infer.sh armB_s1 [armB_s2 ...]
set -eu
W=/gscratch/scrubbed/$USER/crosswalk274
C=/gscratch/makelab/jonf/crosswalk274
mkdir -p logs
S=scripts/analysis/stage1_crosswalk_sdot_274/score_274.slurm
export RAMPNET_ENV=/gscratch/makelab/jonf/envs/sidewalkcv2 RELEASED=0 ROOT=$W/root_v4r
flat() {  # split_name ids_file pano_dir preds_dir
    BPRIME=1 SPLIT_NAME=$1 IDS_FILE=$2 BPRIME_PANOS=$3 BPRIME_PREDS=$4 sbatch --parsable --job-name="cwarmb_inf_${1}_$name" $S
}
for name in "$@"; do
    seed=${name##*_s}
    case $name in armB_s[123]) label=crosswalk_armb ;; *) echo "FATAL: unknown run $name" >&2; exit 1 ;; esac
    [ "$seed" != 1 ] && label=${label}_seed$seed
    ckpt=$(ls "$C/$name"/final_step_*.pth)
    export FT_LABEL=$label FT_CKPT=$ckpt FT_SHA=$(cut -d' ' -f1 "$ckpt.sha256")
    jobs="$(PREDS=$W/score_preds_armb sbatch --parsable --job-name="cwarmb_inf_valtest_$name" $S)"
    jobs="$jobs $(flat juneau-ak $W/recall285/juneau-ak_ids.txt $W/recall285/prep_4096 $W/recall285_preds)"
    jobs="$jobs $(flat laurens-ia $W/recall285/laurens-ia_ids.txt $W/recall285/prep_4096 $W/recall285_preds)"
    jobs="$jobs $(flat juneau_eval $W/juneau_eval_ids.txt $W/juneau_eval_4096 $W/juneau_eval_preds)"
    if [ "$seed" = 1 ]; then
        jobs="$jobs $(flat cities $W/confirm_cities_ids.txt $W/confirm_4096 $W/confirm_preds_armb)"
        jobs="$jobs $(flat ps_labels $W/confirm_ps_labels_ids.txt $W/ps_label_4096 $W/confirm_preds_armb)"
        jobs="$jobs $(flat columbia $W/columbia_infer_ids.txt $W/columbia_4096 $W/columbia_preds)"
    fi
    echo "$name $label ${FT_SHA:0:12}: $jobs"
done
