#!/bin/bash
# Score rio_linda (and laurens_mapillary as a gate) with one group of checkpoints per array task. See docs/data/dinov3_rio_linda/PLAN.md.
#SBATCH --account=ckpt-makelab
#SBATCH --partition=ckpt-all
#SBATCH --job-name=dv3_rio
#SBATCH --array=0-2
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --constraint=l40s|l40|a40|a100
#SBATCH --output=/gscratch/scrubbed/jfroehli/overnight_1223/dinov3-check/logs/rio_%A_%a.log
set -euo pipefail
W=/gscratch/scrubbed/jfroehli/overnight_1223/dinov3-check; G=/gscratch/makelab/jonf
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
export HF_HOME=/mmfs1/home/jfroehli/.cache/huggingface     # read only: the released weights
PY=$G/envs/sidewalkcv2/bin/python
cd $W/code
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
score() {   # label sha256 checkpoint
    local extra=()
    if [ "$1" != released ]; then
        echo "$2  $3" | sha256sum -c -
        extra=(--checkpoint "$3" --model-label "$1")
    fi
    "$PY" scripts/analysis/operating_point_curve.py extract ${extra[@]+"${extra[@]}"} --cities laurens_mapillary,rio_linda \
        --score-floor 0.05 --min-distance 10 --cache "$W/caches/$1"
}
case $SLURM_ARRAY_TASK_ID in
0)  score released - -
    export RAMPNET_BACKBONE=convnext_base.dinov3_lvd1689m
    score dino_s1 a0500c73a087c463875cd6874c213d684ad6867103e010ea1ebc4939729b9ba3 $G/rampnet_dinov3_107_s1/checkpoints/final_step_9378.pth ;;
1)  export RAMPNET_BACKBONE=convnext_base.dinov3_lvd1689m
    score dino_s2 c3d32b864aceb7f5cbbee9a4aca07ea083bd258e0252b0b8178c5b20cd51adb1 $G/rampnet_dinov3_107_s2/checkpoints/final_step_9378.pth
    score dino_s42 ec2a63d97d1af5dfe0a9dd3cadab1616729d20f8e3b60342534f898efcce271f $G/rampnet_dinov3_107/checkpoints/epoch_1_step_9378.pth ;;
2)  score v2_s1 9245b67441f407f917b2cfff6ba22d6f8972b95690d9b820a0cd04bfad415289 $G/seedvar/rampnet_s1_best.pth
    score v2_s2 cde8d889539f57cd1c3ce96da0d8cf2135f5013729c2580dad0b245396885e26 $G/seedvar/rampnet_s2_best.pth
    score v2_s3 f731117d592b801af8121d4a6b8f21c382de56f0866818050f0e6e8fd43a7558 $G/seedvar/rampnet_s3_best.pth ;;
esac
