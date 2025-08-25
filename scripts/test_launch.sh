#!/usr/bin/env bash
set -euo pipefail

# Parallelism (override with: NPROC=2 ./scripts/test_launch.sh)
NPROC="${NPROC:-2}"

# Output roots
OUT_ROOT="outputs"
REF_ROOT="${OUT_ROOT}/ref_batches"
SAMPLES_ROOT="${OUT_ROOT}/samples"
METRICS_ROOT="${OUT_ROOT}/metrics"
mkdir -p "${REF_ROOT}" "${SAMPLES_ROOT}" "${METRICS_ROOT}"

# Dataset/model focus for quick testing (easily change these)
DATASET_TAG="bedroom256"
DATA_DIR="data/lsun_val"
IMAGE_SIZE=256
CLASS_COND=False

# Choose model by tag; updates schedule to match scripts/launch.sh
# Options: ct_bedroom256 | cd_bedroom256_lpips | cd_bedroom256_l2
MODEL_TAG="${MODEL_TAG:-ct_bedroom256}"
case "${MODEL_TAG}" in
  ct_bedroom256)
    MODEL_PATH="models/ct_bedroom256.pt"
    TS="0,67,150"; STEPS=151 ;;
  cd_bedroom256_lpips)
    MODEL_PATH="models/cd_bedroom256_lpips.pt"
    TS="0,17,39"; STEPS=40 ;;
  cd_bedroom256_l2)
    MODEL_PATH="models/cd_bedroom256_l2.pt"
    TS="0,18,39"; STEPS=40 ;;
  *)
    echo "Unknown MODEL_TAG: ${MODEL_TAG}"; exit 1 ;;
esac

# Inverse task for this smoke test (changeable)
INVERSE_TASK="${INVERSE_TASK:-inpainting}"  # or: colorization | superres

# Common schedule and sizes (consistent with scripts/launch.sh)
SIGMA_MIN=0.002
SIGMA_MAX=80.0
BATCH=8
NUM_SAMPLES=64

# Arch args for Bedroom-256 (as in scripts/launch.sh)
MODEL_ARGS=(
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
)

REF_NPZ="${REF_ROOT}/${DATASET_TAG}_val.npz"
OUT_DIR="${SAMPLES_ROOT}/${DATASET_TAG}/${INVERSE_TASK}/${MODEL_TAG}"
mkdir -p "${OUT_DIR}"

echo "[1/3] Build ref stats (if missing) -> ${REF_NPZ}"
if [ ! -f "${REF_NPZ}" ]; then
  mpiexec -n "${NPROC}" python evaluations/build_ref_batch.py \
    --data_dir "${DATA_DIR}" \
    --image_size "${IMAGE_SIZE}" \
    --class_cond "${CLASS_COND}" \
    --batch_size 16 \
    --num_samples 300 \
    --out "${REF_NPZ}"
fi

echo "[2/3] Inverse sampling: ${DATASET_TAG} :: ${MODEL_TAG} :: ${INVERSE_TASK}"
mpiexec -n "${NPROC}" python scripts/inverse_sample.py \
  "${MODEL_ARGS[@]}" \
  --model_path "${MODEL_PATH}" \
  --inverse_task "${INVERSE_TASK}" \
  --data_dir "${DATA_DIR}" \
  --batch_size "${BATCH}" \
  --steps "${STEPS}" \
  --ts "${TS}" \
  --num_samples "${NUM_SAMPLES}" \
  --seed 123 \
  --out_dir "${OUT_DIR}"

echo "[3/3] Evaluate FID and LPIPS"
python evaluations/eval_fid.py \
  --samples_npz "${OUT_DIR}/*_samples_*.npz" \
  --ref_batch "${REF_NPZ}" \
  --batch_size 64 \
  --out_csv "${METRICS_ROOT}/fid_${DATASET_TAG}.csv" \
  --tag "${DATASET_TAG}_${MODEL_TAG}_${INVERSE_TASK}"

python evaluations/eval_lpips.py \
  --samples_npz "${OUT_DIR}/*_samples_*.npz" \
  --batch_size 32 \
  --lpips_net vgg \
  --out_csv "${METRICS_ROOT}/lpips_${DATASET_TAG}.csv" \
  --tag "${DATASET_TAG}_${MODEL_TAG}_${INVERSE_TASK}"

echo "test_launch complete."
echo "  Ref:     ${REF_ROOT}"
echo "  Samples: ${SAMPLES_ROOT}"
echo "  Metrics: ${METRICS_ROOT}"