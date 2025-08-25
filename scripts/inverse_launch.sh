#!/usr/bin/env bash
set -euo pipefail

# Parallelism (override with: NPROC=8 ./scripts/inverse_launch.sh)
NPROC="${NPROC:-8}"

# Output roots
OUT_ROOT="outputs"
REF_ROOT="${OUT_ROOT}/ref_batches"
SAMPLES_ROOT="${OUT_ROOT}/samples"
METRICS_ROOT="${OUT_ROOT}/metrics"
mkdir -p "${REF_ROOT}" "${SAMPLES_ROOT}" "${METRICS_ROOT}"

# ------------------------------------------------------------------
# Common Karras schedule (consistent with scripts/launch.sh)
# ------------------------------------------------------------------
SIGMA_MIN=0.002
SIGMA_MAX=80.0

# ------------------------------------------------------------------
# ImageNet-64 (class-conditional) settings
# ------------------------------------------------------------------
IMN_TAG="imagenet64"
IMN_DATA_DIR="data/imagenet64_val"
IMN_REF_NPZ="${REF_ROOT}/${IMN_TAG}_val.npz"
IMN_IMAGE_SIZE=64
IMN_CLASS_COND=True
IMN_BATCH=256
IMN_NUM_SAMPLES=10000
# Two-step schedule in launch.sh for CT/CD on ImageNet-64
IMN_TS="0,22,39"
IMN_STEPS=40
# Tasks to run for this dataset
IMN_TASKS=("inpainting" "colorization")

# Model arch args (as in launch.sh for ImageNet-64)
IMN_MODEL_ARGS=(
  --training_mode consistency_distillation
  --attention_resolutions 32,16,8
  --class_cond "${IMN_CLASS_COND}"
  --use_scale_shift_norm True
  --dropout 0.0
  --image_size ${IMN_IMAGE_SIZE}
  --num_channels 192
  --num_head_channels 64
  --num_res_blocks 3
  --resblock_updown True
  --use_fp16 True
  --weight_schedule uniform
  --sigma_min ${SIGMA_MIN}
  --sigma_max ${SIGMA_MAX}
)

# Available models (only runs if the file exists)
IMN_EXPERIMENTS=(
  "ct_imagenet64:models/ct_imagenet64.pt"
  "cd_imagenet64_lpips:models/cd_imagenet64_lpips.pt"
  "cd_imagenet64_l2:models/cd_imagenet64_l2.pt"
)

# ------------------------------------------------------------------
# LSUN Bedroom-256 (unconditional) settings
# ------------------------------------------------------------------
BED_TAG="bedroom256"
BED_DATA_DIR="data/lsun_val"
BED_REF_NPZ="${REF_ROOT}/${BED_TAG}_val.npz"
BED_IMAGE_SIZE=256
BED_CLASS_COND=False
BED_BATCH=32
BED_NUM_SAMPLES=1000
# Tasks to run for this dataset
BED_TASKS=("inpainting" "superres")

# Model arch args (as in launch.sh for Bedroom-256)
BED_MODEL_ARGS=(
  --training_mode consistency_distillation
  --attention_resolutions 32,16,8
  --class_cond "${BED_CLASS_COND}"
  --use_scale_shift_norm False
  --dropout 0.0
  --image_size ${BED_IMAGE_SIZE}
  --num_channels 256
  --num_head_channels 64
  --num_res_blocks 2
  --resblock_updown True
  --use_fp16 True
  --weight_schedule uniform
  --sigma_min ${SIGMA_MIN}
  --sigma_max ${SIGMA_MAX}
)

# Available models (only runs if the file exists)
BED_EXPERIMENTS=(
  "ct_bedroom256:models/ct_bedroom256.pt"
  "cd_bedroom256_lpips:models/cd_bedroom256_lpips.pt"
  "cd_bedroom256_l2:models/cd_bedroom256_l2.pt"
)

# ------------------------------------------------------------------
# Helper: build FID reference stats if missing
# ------------------------------------------------------------------
build_ref() {
  local data_dir="$1"
  local image_size="$2"
  local class_cond="$3"
  local batch="$4"
  local num_samples="$5"
  local out_npz="$6"

  if [ ! -f "${out_npz}" ]; then
    echo "[build_ref_batch] ${out_npz}"
    mpiexec -n "${NPROC}" python evaluations/build_ref_batch.py \
      --data_dir "${data_dir}" \
      --image_size "${image_size}" \
      --class_cond "${class_cond}" \
      --batch_size "${batch}" \
      --num_samples "${num_samples}" \
      --out "${out_npz}"
  fi
}

# ------------------------------------------------------------------
# ImageNet-64: ref stats, sampling, evaluation
# ------------------------------------------------------------------
build_ref "${IMN_DATA_DIR}" "${IMN_IMAGE_SIZE}" "${IMN_CLASS_COND}" 256 50000 "${IMN_REF_NPZ}"

for kv in "${IMN_EXPERIMENTS[@]}"; do
  IFS=":" read -r tag model_path <<< "${kv}"
  [ -f "${model_path}" ] || { echo "Skip (missing): ${model_path}"; continue; }

  for task in "${IMN_TASKS[@]}"; do
    OUT_DIR="${SAMPLES_ROOT}/${IMN_TAG}/${task}/${tag}"
    mkdir -p "${OUT_DIR}"

    echo "[inverse_sample] ${IMN_TAG} :: ${tag} :: ${task}"
    mpiexec -n "${NPROC}" python scripts/inverse_sample.py \
      "${IMN_MODEL_ARGS[@]}" \
      --model_path "${model_path}" \
      --inverse_task "${task}" \
      --data_dir "${IMN_DATA_DIR}" \
      --batch_size "${IMN_BATCH}" \
      --steps "${IMN_STEPS}" \
      --ts "${IMN_TS}" \
      --num_samples "${IMN_NUM_SAMPLES}" \
      --seed 42 \
      --out_dir "${OUT_DIR}"

    echo "[eval_fid] ${IMN_TAG} :: ${tag} :: ${task}"
    python evaluations/eval_fid.py \
      --samples_npz "${OUT_DIR}/*_samples_*.npz" \
      --ref_batch "${IMN_REF_NPZ}" \
      --batch_size 512 \
      --out_csv "${METRICS_ROOT}/fid_${IMN_TAG}.csv" \
      --tag "${IMN_TAG}_${tag}_${task}"

    echo "[eval_lpips] ${IMN_TAG} :: ${tag} :: ${task}"
    python evaluations/eval_lpips.py \
      --samples_npz "${OUT_DIR}/*_samples_*.npz" \
      --batch_size 256 \
      --lpips_net vgg \
      --out_csv "${METRICS_ROOT}/lpips_${IMN_TAG}.csv" \
      --tag "${IMN_TAG}_${tag}_${task}"
  done
done

# ------------------------------------------------------------------
# Bedroom-256: ref stats, sampling, evaluation
# ------------------------------------------------------------------
build_ref "${BED_DATA_DIR}" "${BED_IMAGE_SIZE}" "${BED_CLASS_COND}" 64 300 "${BED_REF_NPZ}"

for kv in "${BED_EXPERIMENTS[@]}"; do
  IFS=":" read -r tag model_path <<< "${kv}"
  [ -f "${model_path}" ] || { echo "Skip (missing): ${model_path}"; continue; }

  # Per-model schedules consistent with launch.sh
  case "${tag}" in
    ct_bedroom256)    TS="0,67,150"; STEPS=151 ;;
    cd_bedroom256_lpips) TS="0,17,39";  STEPS=40  ;;
    cd_bedroom256_l2)    TS="0,18,39";  STEPS=40  ;;
    *) TS="0,17,39"; STEPS=40 ;;
  esac

  for task in "${BED_TASKS[@]}"; do
    OUT_DIR="${SAMPLES_ROOT}/${BED_TAG}/${task}/${tag}"
    mkdir -p "${OUT_DIR}"

    echo "[inverse_sample] ${BED_TAG} :: ${tag} :: ${task}"
    mpiexec -n "${NPROC}" python scripts/inverse_sample.py \
      "${BED_MODEL_ARGS[@]}" \
      --model_path "${model_path}" \
      --inverse_task "${task}" \
      --data_dir "${BED_DATA_DIR}" \
      --batch_size "${BED_BATCH}" \
      --steps "${STEPS}" \
      --ts "${TS}" \
      --num_samples "${BED_NUM_SAMPLES}" \
      --seed 44 \
      --out_dir "${OUT_DIR}"

    echo "[eval_fid] ${BED_TAG} :: ${tag} :: ${task}"
    python evaluations/eval_fid.py \
      --samples_npz "${OUT_DIR}/*_samples_*.npz" \
      --ref_batch "${BED_REF_NPZ}" \
      --batch_size 256 \
      --out_csv "${METRICS_ROOT}/fid_${BED_TAG}.csv" \
      --tag "${BED_TAG}_${tag}_${task}"

    echo "[eval_lpips] ${BED_TAG} :: ${tag} :: ${task}"
    python evaluations/eval_lpips.py \
      --samples_npz "${OUT_DIR}/*_samples_*.npz" \
      --batch_size 128 \
      --lpips_net vgg \
      --out_csv "${METRICS_ROOT}/lpips_${BED_TAG}.csv" \
      --tag "${BED_TAG}_${tag}_${task}"
  done
done

echo "inverse_launch complete."
echo "  Ref:     ${REF_ROOT}"
echo "  Samples: ${SAMPLES_ROOT}"
echo "  Metrics: ${METRICS_ROOT}"