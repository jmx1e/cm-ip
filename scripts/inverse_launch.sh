#!/usr/bin/env bash
set -e

# Requirements:
# - Pretrained model checkpoint(s) in models/
# - Datasets in data/
# - Reference stats npz for metrics via --ref_batch (contains mu, sigma, mu_s, sigma_s, mu_clip, sigma_clip),
#   same format used in scripts/ternary_search.py. Place them under ref_batches/ or adjust the path.

# ImageNet-64 (class-conditional) inpainting with a consistency-distilled model
mpiexec -n 8 python scripts/inverse_sample.py \
  --training_mode consistency_distillation \
  --data_dir data/imagenet64 \
  --ref_batch ref_batches/imagenet64.npz \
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
  --seed 42

# LSUN Bedroom-256 (unconditional) inpainting with a consistency-distilled model
mpiexec -n 8 python scripts/inverse_sample.py \
  --training_mode consistency_distillation \
  --data_dir data/bedroom256 \
  --ref_batch ref_batches/bedroom256.npz \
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
  --seed 42