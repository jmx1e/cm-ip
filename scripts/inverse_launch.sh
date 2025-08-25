#!/usr/bin/env bash
set -e

# Requirements:
# - Pretrained model checkpoint(s) in models/
# - Datasets in data/
# - Reference stats npz for FID via --ref_batch (contains mu, sigma, mu_s, sigma_s, mu_clip, sigma_clip)
#   Build them first with evaluations/build_ref_batch.py if missing.
# - For LPIPS: pip install -r evaluations/requirements.txt

# Optionally pre-build reference stats (default: build from validation/test split for fairness)
# mpiexec -n 8 python evaluations/build_ref_batch.py \
#   --data_dir data/imagenet64_val \
#   --image_size 64 \
#   --class_cond True \
#   --batch_size 256 \
#   --num_samples 50000 \
#   --out ref_batches/imagenet64_val.npz

# 1) ImageNet-64 (class-conditional) inpainting: generate reconstructions (.npz with samples + gt)
mpiexec -n 8 python scripts/inverse_sample.py \
  --training_mode consistency_distillation \
  --data_dir data/imagenet64_val \
  --model_path models/ct_imagenet64.pt \
  --attention_resolutions 32,16,8 \
  --class_cond True \
  --use_scale_shift_norm True \
  --dropout 0.0 \
  --image_size 64 \
  --num_channels 192 \
  --num_head_channels 64 \
  --num_res_blocks 3 \
  --resblock_updown True \
  --use_fp16 True \
  --weight_schedule uniform \
  --batch_size 256 \
  --steps 40 \
  --ts 0,22,39 \
  --sigma_min 0.002 \
  --sigma_max 80.0 \
  --seed 42 \
  --out_dir samples/imagenet64

# 2) Evaluate FID on the saved .npz (compares to ref stats from val set)
python evaluations/eval_fid.py \
  --samples_npz samples/imagenet64/inpainting_samples_*.npz \
  --ref_batch ref_batches/imagenet64_val.npz \
  --batch_size 512 \
  --out_csv metrics/fid_imagenet64.csv \
  --tag imagenet64_ct

# 3) Evaluate LPIPS on the saved .npz (samples vs gt pairs)
python evaluations/eval_lpips.py \
  --samples_npz samples/imagenet64/inpainting_samples_*.npz \
  --batch_size 256 \
  --lpips_net vgg \
  --out_csv metrics/lpips_imagenet64.csv \
  --tag imagenet64_ct

# LSUN Bedroom-256 (unconditional)
# Recommended: build FID ref stats from the validation split for fairness.
# mpiexec -n 8 python evaluations/build_ref_batch.py \
#   --data_dir data/lsun_val \
#   --image_size 256 \
#   --class_cond False \
#   --batch_size 64 \
#   --num_samples 300 \
#   --out ref_batches/bedroom256_val.npz

mpiexec -n 8 python scripts/inverse_sample.py \
  --training_mode consistency_distillation \
  --data_dir data/lsun_val \
  --model_path models/ct_bedroom256.pt \
  --attention_resolutions 32,16,8 \
  --class_cond False \
  --use_scale_shift_norm False \
  --dropout 0.0 \
  --image_size 256 \
  --num_channels 256 \
  --num_head_channels 64 \
  --num_res_blocks 2 \
  --resblock_updown True \
  --use_fp16 True \
  --weight_schedule uniform \
  --batch_size 32 \
  --steps 40 \
  --ts 0,17,39 \
  --sigma_min 0.002 \
  --sigma_max 80.0 \
  --seed 42 \
  --out_dir samples/bedroom256

python evaluations/eval_fid.py \
  --samples_npz samples/bedroom256/inpainting_samples_*.npz \
  --ref_batch ref_batches/bedroom256_val.npz \
  --batch_size 256 \
  --out_csv metrics/fid_bedroom256.csv \
  --tag bedroom256_ct

python evaluations/eval_lpips.py \
  --samples_npz samples/bedroom256/inpainting_samples_*.npz \
  --batch_size 128 \
  --lpips_net vgg \
  --out_csv metrics/lpips_bedroom256.csv \
  --tag bedroom256_ct