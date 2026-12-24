# Sourced by the openrig jobs: unpack the sidewalkcv2 env to node-local disk (GPFS imports stall; see
# stage_two/run_finetune_control.slurm) and set PY, offline hub access and no .pyc writes.
ENV_TAR=${ENV_TAR:-/gscratch/scrubbed/jfroehli/control263/sidewalkcv2_env.tar}
LOCAL_ENV_DIR="/scr/$USER/openrig_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export HF_HOME=${HF_HOME:-/gscratch/scrubbed/jfroehli/hf} HF_HUB_OFFLINE=1
mkdir -p "$LOCAL_ENV_DIR"
trap 'rm -rf "$LOCAL_ENV_DIR"' EXIT
if [ -f "$ENV_TAR" ] && tar xf "$ENV_TAR" -C "$LOCAL_ENV_DIR"; then
    RAMPNET_ENV="$LOCAL_ENV_DIR/sidewalkcv2"
else
    RAMPNET_ENV=/gscratch/makelab/jonf/envs/sidewalkcv2
fi
PY="$RAMPNET_ENV/bin/python"
echo "job ${SLURM_JOB_ID} restarts ${SLURM_RESTART_COUNT:-0} node ${SLURM_NODELIST} env $RAMPNET_ENV"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
