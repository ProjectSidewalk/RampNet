#!/bin/bash
# Evaluation read, no training: the 3-seed DINOv3 mean heatmap on reviewed splits (the ceiling a
# distilled single model could reach).
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=or_ensb
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=g3110
#SBATCH --constraint=l40s|l40|a40|a100
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/openrig/logs/ensb_%j.log
set -euo pipefail
O=/gscratch/scrubbed/jfroehli/overnight_1223/openrig; B=/gscratch/makelab/jonf/rampnet_benchmark
source $O/repo/scripts/openrig/local_env.sh
cd $O/repo; mkdir -p $O/ensb; : > $O/ensb_panos.tmp; R=
for s in laurens_mapillary bayonne juneau sao_paulo annapolis bend clovis gainesville laurens_gsv morgantown paterson; do
    "$PY" - $s >> $O/ensb_panos.tmp <<'P'
import json, sys
c = json.load(open(f'docs/data/dinov3_107/caches/a1_e1/{sys.argv[1]}.json'))
for p in c['panos']:
    print(json.dumps({'id': p['pano'], 'set': sys.argv[1]}))
P
    R=$R${R:+,}$s=$B/$s/panos
done
mv $O/ensb_panos.tmp $O/ensb_panos.jsonl; wc -l $O/ensb_panos.jsonl
"$PY" scripts/openrig/harvest_infer.py --flat --panos $O/ensb_panos.jsonl --roots $R --part 200 --out $O/ensb \
  --ckpt s42=$O/init/dinov3_s42.pth --ckpt s1=$O/init/dinov3_s1.pth --ckpt s2=$O/init/dinov3_s2.pth
