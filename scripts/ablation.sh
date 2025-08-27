#!/usr/bin/env bash
# Safer but non-fatal: continue on errors and log them.
set -uo pipefail

# Quantitative ablation on LSUN Bedroom-256 for consistency models (CT, CD(LPIPS), CD(L2)).
# - NFE in {2,4,...,40}
# - Evenly spaced --ts over [0, steps-1], last index forced to steps-1
# - Samples: 300, batch_size: 32, seed: 123
# - Metrics: FID, LPIPS, runtime
# - Plot: outputs/metrics/bedroom256_ablation.png

OUT_ROOT="outputs"
REF_ROOT="${OUT_ROOT}/ref_batches"
SAMPLES_ROOT="${OUT_ROOT}/samples"
METRICS_ROOT="${OUT_ROOT}/metrics"
mkdir -p "${REF_ROOT}" "${SAMPLES_ROOT}" "${METRICS_ROOT}"

ERR_LOG="${METRICS_ROOT}/bedroom256_ablation_errors.log"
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

# Dataset/model settings (match launch.sh for Bedroom-256)
DATA_DIR="data/lsun_val"
IMAGE_SIZE=256
CLASS_COND=False
SIGMA_MIN=0.002
SIGMA_MAX=80.0

# Required checkpoints
declare -a MODELS=(
  "ct_bedroom256:models/ct_bedroom256.pt:151"
  "cd_bedroom256_lpips:models/cd_bedroom256_lpips.pt:40"
  "cd_bedroom256_l2:models/cd_bedroom256_l2.pt:40"
)

missing=0
for kv in "${MODELS[@]}"; do
  IFS=":" read -r tag path steps <<< "${kv}"
  if [ ! -f "${path}" ]; then
    warn "Missing checkpoint: ${path} (for ${tag})"
    missing=1
  fi
done
[ $missing -eq 0 ] || log "Continuing; missing models will be skipped."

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

# Helper: generate evenly spaced ts (length = K+1) in [0, steps-1], last forced to steps-1
gen_ts() {
  local steps="$1"  # total steps, e.g., 40 -> indices [0..39], 151 -> [0..150]
  local k="$2"      # NFE
  python - <<'PY' "$steps" "$k"
import sys, numpy as np
steps = int(sys.argv[1]); k = int(sys.argv[2])
last = steps - 1
ts = np.round(np.linspace(0, last, k + 1)).astype(int)
ts[-1] = last
print(",".join(map(str, ts.tolist())))
PY
}

# Common inverse_sample args for Bedroom-256
COMMON_ARGS=(
  --training_mode consistency_distillation
  --attention_resolutions 32,16,8
  --class_cond "${CLASS_COND}"
  --use_scale_shift_norm False
  --dropout 0.0
  --image_size "${IMAGE_SIZE}"
  --num_channels 256
  --num_head_channels 64
  --num_res_blocks 2
  --resblock_updown True
  --use_fp16 True
  --weight_schedule uniform
  --sigma_min "${SIGMA_MIN}"
  --sigma_max "${SIGMA_MAX}"
  --data_dir "${DATA_DIR}"
  --inverse_task inpainting
  --batch_size 32
  --num_samples 300
  --seed 123
)

log "Begin sampling sweep (60 runs target)"
# NFE sweep: 2,4,...,40
for kv in "${MODELS[@]}"; do
  IFS=":" read -r tag model_path steps <<< "${kv}"
  [ -f "${model_path}" ] || { warn "Skip model (missing): ${tag} (${model_path})"; continue; }

  log "== Model: ${tag} (steps=${steps}) =="
  for K in $(seq 2 2 40); do
    TS="$(gen_ts "${steps}" "${K}")"
    # Expected standardized output path from scripts/inverse_sample.py
    OUT_DIR="outputs/samples/inpainting/${tag}/${K}"
    OUT_NPZ="${OUT_DIR}/samples_300x256x256x3.npz"
    if [ -f "${OUT_NPZ}" ]; then
      log "Skip (exists): ${OUT_NPZ}"
      continue
    fi
    run_cmd "inverse_sample ${tag} NFE=${K} ts=[${TS}]" \
      python scripts/inverse_sample.py \
        "${COMMON_ARGS[@]}" \
        --model_path "${model_path}" \
        --steps "${steps}" \
        --ts "${TS}"
  done
done

log "Aggregate metrics (dedupe-aware CSV writers)"
run_cmd "eval_fid aggregate"   python evaluations/eval_fid.py
run_cmd "eval_lpips aggregate" python evaluations/eval_lpips.py --lpips_net vgg
run_cmd "eval_time aggregate"  python evaluations/eval_time.py

# Plot (non-fatal by design)
PLOT_OUT="${METRICS_ROOT}/bedroom256_ablation.png"
run_cmd "plot bedroom256 ablation -> ${PLOT_OUT}" \
  python scripts/plot_bedroom256_ablation.py \
    --task inpainting \
    --out "${PLOT_OUT}"

log "Done. Errors (if any) logged to: ${ERR_LOG}"
echo "Figure (if any) saved to: ${PLOT_OUT}"