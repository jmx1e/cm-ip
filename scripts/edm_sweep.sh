#!/usr/bin/env bash
# Safer but non-fatal: continue on errors and log them.
set -uo pipefail

OUT_ROOT="outputs"
REF_ROOT="${OUT_ROOT}/ref_batches"
SAMPLES_ROOT="${OUT_ROOT}/samples"
METRICS_ROOT="${OUT_ROOT}/metrics"
mkdir -p "${REF_ROOT}" "${SAMPLES_ROOT}" "${METRICS_ROOT}"

ERR_LOG="${METRICS_ROOT}/edm_bedroom256_sweep_errors.log"
: > "${ERR_LOG}"

ts() { date +"%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(ts)] $*"; }
warn() { echo "[$(ts)] [WARN] $*" | tee -a "${ERR_LOG}"; }

run_cmd() {
  # run_cmd <what> <cmd...>
  local what="$1"; shift
  log "START: ${what}"
  set +e
  "$@"
  local ec=$?
  set -e +o posix 2>/dev/null || true
  if [ $ec -ne 0 ]; then
    warn "FAILED (${ec}): ${what}"
    return 0  # swallow error to keep going
  fi
  log "OK: ${what}"
}

# Dataset/model settings (match launch.sh for Bedroom-256 EDM)
DATA_DIR="data/lsun_val"
IMAGE_SIZE=256
CLASS_COND=False
SIGMA_MIN=0.002
SIGMA_MAX=80.0

MODEL_PATH="models/edm_bedroom256_ema.pt"
TAG="$(basename "${MODEL_PATH}" .pt)"
if [ ! -f "${MODEL_PATH}" ]; then
  warn "Missing checkpoint: ${MODEL_PATH}"
  exit 0
fi

# Build FID reference stats for bedroom256 (300 samples) if missing
REF_NPZ="${REF_ROOT}/bedroom256_val.npz"
if [ ! -f "${REF_NPZ}" ]; then
  run_cmd "build_ref_batch -> ${REF_NPZ}" \
    python evaluations/build_ref_batch.py \
      --data_dir "${DATA_DIR}" \
      --image_size "${IMAGE_SIZE}" \
      --class_cond "${CLASS_COND}" \
      --batch_size 64 \
      --num_samples 300 \
      --out "${REF_NPZ}"
fi

# Common inverse_sample args for EDM Bedroom-256 (match launch.sh)
COMMON_ARGS=(
  --training_mode edm
  # --sampler heun          # remove: inverse_sample.py has no --sampler
  --attention_resolutions 32,16,8
  --class_cond "${CLASS_COND}"
  --use_scale_shift_norm False
  --dropout 0.1
  --image_size "${IMAGE_SIZE}"
  --num_channels 256
  --num_head_channels 64
  --num_res_blocks 2
  --resblock_updown True
  --use_fp16 True
  --weight_schedule karras
  --sigma_min "${SIGMA_MIN}"
  --sigma_max "${SIGMA_MAX}"
  --data_dir "${DATA_DIR}"
  --inverse_task inpainting
  --batch_size 32
  --num_samples 300
  --seed 123
)

log "Begin EDM Bedroom-256 sweep (20 runs: steps in {2,4,...,40})"
for K in $(seq 2 2 40); do
  OUT_DIR="outputs/samples/inpainting/${TAG}/${K}"
  OUT_NPZ="${OUT_DIR}/samples_300x256x256x3.npz"
  if [ -f "${OUT_NPZ}" ]; then
    log "Skip (exists): ${OUT_NPZ}"
    continue
  fi
  run_cmd "inverse_sample ${TAG} steps=${K}" \
    python scripts/inverse_sample.py \
      "${COMMON_ARGS[@]}" \
      --model_path "${MODEL_PATH}" \
      --steps "${K}"
done

log "Aggregate metrics (dedupe-aware CSV writers)"
run_cmd "eval_fid aggregate"   python evaluations/eval_fid.py
run_cmd "eval_lpips aggregate" python evaluations/eval_lpips.py --lpips_net vgg
run_cmd "eval_time aggregate"  python evaluations/eval_time.py

log "Done. Errors (if any) logged to: ${ERR_LOG}"