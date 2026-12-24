#!/bin/bash
# The whole parked experiment in one command, on klone: six fine-tunes (2 GPUs each, 3 at a time) and,
# when all six finish, scoring. NOT RECOMMENDED: see REPORT.md. Re-running is safe (finished runs exit).
set -euo pipefail
D=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/repo/scripts/openrig; ids=; prev=()
[ "${1:-}" = --yes ] || { echo "read REPORT.md first; run with --yes to submit"; exit 1; }
n=0
for s in 42 1 2; do for a in T C; do
    dep=; [ $n -ge 3 ] && dep="--dependency=afterany:${prev[$((n - 3))]}"
    j=$(sbatch --parsable $dep --export=ALL,ARM=$a,SEED=$s $D/train.slurm); prev+=($j); ids+=":$j"; n=$((n + 1)); echo "$a seed $s: $j"
done; done
sbatch --array=0-5 --dependency=afterok$ids $D/score.slurm
