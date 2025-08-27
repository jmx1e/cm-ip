"""
Sample usage:
python scripts/inverse_sample.py \
  --training_mode consistency_distillation \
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
  --data_dir data/lsun_val \
  --model_path models/cd_bedroom256_lpips.pt \
  --inverse_task inpainting \
  --batch_size 32 \
  --num_samples 300 \
  --steps 40 \
  --ts "0,13,26,39" \
  --seed 123
"""

import argparse
import os
import json
import time  # added

import numpy as np
import torch as th

from cm import dist_util, logger
from cm.image_datasets import load_data  # image loader for conditioning images
from cm.script_util import (
    NUM_CLASSES,
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)
from cm.random_util import get_generator
from cm.karras_diffusion import (
    iterative_inpainting,
    iterative_colorization,
    iterative_superres,
)


def main():
    args = create_argparser().parse_args()

    dist_util.setup_dist()
    logger.configure()
    # Select inverse solver by task.
    solvers = {
        "inpainting": iterative_inpainting,
        "colorization": iterative_colorization,
        "superres": iterative_superres,
    }
    if args.inverse_task not in solvers:
        raise ValueError(
            f"Unknown --inverse_task '{args.inverse_task}'. "
            f"Choose from {list(solvers.keys())}"
        )
    solver = solvers[args.inverse_task]

    # Decide whether to use boundary-condition scaling in the denoiser.
    distillation = "consistency" in args.training_mode

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys()),
        distillation=distillation,
    )
    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )
    model.to(dist_util.dev())
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    logger.log("creating data loader...")
    batch_size = args.batch_size
    data = load_data(
        data_dir=args.data_dir,
        batch_size=batch_size,
        image_size=args.image_size,
        class_cond=args.class_cond,
    )

    # Timesteps list for the iterative sampler.
    if len(args.ts) > 0:
        ts = tuple(int(x) for x in args.ts.split(","))
    else:
        ts = tuple(range(args.steps))

    # Compute NFE and normalized output directory structure:
    # - consistency models: NFE = len(ts) - 1
    # - edm: NFE = args.steps
    if "consistency" in args.training_mode:
        nfe = max(len(ts) - 1, 0)
    else:
        nfe = int(args.steps)

    # Model name from checkpoint filename (e.g., cd_bedroom256_lpips.pt -> cd_bedroom256_lpips)
    model_name = os.path.splitext(os.path.basename(args.model_path))[0]

    # New standardized output directory (ignores args.out_dir)
    std_out_dir = os.path.join("outputs", "samples", args.inverse_task, model_name, str(nfe))
    os.makedirs(std_out_dir, exist_ok=True)
    logger.log(f"standardized samples dir: {std_out_dir}")

    # RNG for sampling
    generator = get_generator(args.generator, args.num_samples, args.seed)

    # Buffers
    all_images, all_gts, all_meas, all_labels = [], [], [], []

    # Timing accumulators (exclude model/data loader setup)
    total_sample_time = 0.0
    total_sample_count = 0

    created = 0
    while created < args.num_samples:
        batch_data = next(data)
        
        # Handle different loader return formats
        if len(batch_data) == 3:
            batch, cond, _ = batch_data
        elif len(batch_data) == 2:
            batch, cond = batch_data
        else:
            batch = batch_data[0]
            cond = {}
            
        batch = batch.to(dist_util.dev())
        model_kwargs = {k: v.to(dist_util.dev()) for k, v in cond.items()} if args.class_cond else {}

        # Distiller returns predicted x0 at noise level sigma
        def distiller(x_t, sigma):
            _, denoised = diffusion.denoise(model, x_t, sigma, **model_kwargs)
            if args.clip_denoised:
                denoised = denoised.clamp(-1, 1)
            return denoised

        # Initial noisy latents shaped like the conditioning images.
        x_T = generator.randn_like(batch) * args.sigma_max

        # Run the selected inverse solver. Try to get measurement from solver; fall back if missing.
        t0 = time.perf_counter()
        out = solver(
            distiller,
            images=batch,
            x=x_T,
            ts=ts,
            t_min=args.sigma_min,
            t_max=args.sigma_max,
            rho=diffusion.rho,
            steps=args.steps,
            generator=generator,
        )
        t1 = time.perf_counter()
        total_sample_time += (t1 - t0)
        total_sample_count += int(batch.shape[0])
        if isinstance(out, (tuple, list)):
            sample = out[0]
            meas = out[1] if len(out) > 1 else None
        else:
            sample, meas = out, None

        # Fallback measurement if solver didn't return one (best-effort, task-aware).
        if meas is None:
            mask_key = None
            for k in ("mask", "inpaint_mask", "S", "s"):
                if isinstance(cond, dict) and (k in cond):
                    mask_key = k
                    break
            if args.inverse_task == "inpainting" and mask_key is not None:
                # Assume cond[mask] in {0,1}; fill with -1 (wiped region)
                m = cond[mask_key].to(batch)
                meas = batch * (1 - m) + (-1.0) * m
            elif args.inverse_task == "colorization":
                # Grayscale luminance as measurement
                r, g, b = batch[:, 0:1], batch[:, 1:2], batch[:, 2:3]
                y = 0.2126 * r + 0.7152 * g + 0.0722 * b
                meas = y.repeat(1, 3, 1, 1)
            elif args.inverse_task == "superres":
                # As a safe default, store GT as measurement if unavailable
                meas = batch
            else:
                meas = batch
            logger.log(f"[warn] solver did not return 'meas'; wrote fallback for {args.inverse_task}")

        # Saveable uint8 samples and GT in NHWC.
        sample_u8 = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8).permute(0, 2, 3, 1).contiguous()
        gt_u8 = ((batch + 1) * 127.5).clamp(0, 255).to(th.uint8).permute(0, 2, 3, 1).contiguous()
        meas_u8 = ((meas + 1) * 127.5).clamp(0, 255).to(th.uint8).permute(0, 2, 3, 1).contiguous()

        # Collect
        all_images.append(sample_u8.cpu().numpy())
        all_gts.append(gt_u8.cpu().numpy())
        all_meas.append(meas_u8.cpu().numpy())

        if args.class_cond and "y" in model_kwargs:
            labels = model_kwargs["y"]
            all_labels.append(labels.cpu().numpy())

        created = len(all_images) * batch_size
        logger.log(f"created {min(created, args.num_samples)} samples")

    # Stack and slice to requested count.
    arr = np.concatenate(all_images, axis=0)[: args.num_samples]
    gt_arr = np.concatenate(all_gts, axis=0)[: args.num_samples]
    meas_arr = np.concatenate(all_meas, axis=0)[: args.num_samples]
    if args.class_cond:
        label_arr = np.concatenate(all_labels, axis=0)[: args.num_samples]

    # Final timing
    avg_time_per_sample = float(total_sample_time) / max(int(total_sample_count), 1)
    logger.log(f"total sampling time (sec): {total_sample_time:.6f}  |  avg per-sample (sec): {avg_time_per_sample:.6f}")

    # Save samples, GT, and measurements as .npz (decoupled from evaluation).
    # Filename is normalized to: "samples_<NxHxWxC>.npz"
    shape_str = "x".join([str(x) for x in arr.shape])
    out_path = os.path.join(std_out_dir, f"samples_{shape_str}.npz")
    logger.log(f"saving samples to {out_path}")
    if args.class_cond:
        np.savez(
            out_path,
            arr_0=arr,
            gt=gt_arr,
            meas=meas_arr,
            labels=label_arr,
            time_total_sec=np.array(total_sample_time, dtype=np.float64),
            time_per_sample_sec=np.array(avg_time_per_sample, dtype=np.float64),
        )
    else:
        np.savez(
            out_path,
            arr_0=arr,
            gt=gt_arr,
            meas=meas_arr,
            time_total_sec=np.array(total_sample_time, dtype=np.float64),
            time_per_sample_sec=np.array(avg_time_per_sample, dtype=np.float64),
        )

    logger.log(f"{args.inverse_task} complete")


def create_argparser():
    defaults = dict(
        training_mode="consistency_distillation",  # or "edm", "consistency_training"
        generator="determ",
        clip_denoised=True,
        num_samples=10000,
        batch_size=16,
        steps=40,
        model_path="",
        data_dir="",
        out_dir="samples",
        out_npz="",
        seed=42,
        ts="",  # e.g., "0,22,39"
        # Select inverse task: inpainting, colorization, superres
        inverse_task="inpainting",
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()