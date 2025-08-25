import argparse
import os
import json

import numpy as np
import torch as th
import torch.distributed as dist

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
from cm.karras_diffusion import iterative_inpainting
from evaluations.th_evaluator import FIDAndIS


def main():
    args = create_argparser().parse_args()

    dist_util.setup_dist()
    logger.configure()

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

    logger.log("initializing metrics...")
    fid_is = FIDAndIS()
    fid_is.set_ref_batch(args.ref_batch)
    ref_fid_stats, _, _ = fid_is.get_ref_batch(args.ref_batch)

    logger.log("sampling (inpainting)...")
    all_images = []
    all_labels = []
    all_preds = []

    generator = get_generator(args.generator, args.num_samples, args.seed)

    def _gather_tensor(t):
        gathered = [th.zeros_like(t) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, t)  # gather not supported with NCCL
        return gathered

    created = 0
    while created < args.num_samples:
        batch, cond, _ = next(data)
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

        # Run iterative inpainting (returns final x and possibly the composite images)
        sample, _ = iterative_inpainting(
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

        # Collect activations for metrics before uint8 conversion.
        pred, _, _, _, _ = fid_is.get_preds(sample)

        # Saveable uint8 samples.
        sample_u8 = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
        sample_u8 = sample_u8.permute(0, 2, 3, 1).contiguous()

        gathered_samples = _gather_tensor(sample_u8)
        gathered_preds = _gather_tensor(pred)
        all_images.extend([g.cpu().numpy() for g in gathered_samples])
        all_preds.extend([g.cpu().numpy() for g in gathered_preds])

        if args.class_cond and "y" in model_kwargs:
            labels = model_kwargs["y"]
            gathered_labels = _gather_tensor(labels)
            all_labels.extend([g.cpu().numpy() for g in gathered_labels])

        created = len(all_images) * batch_size
        logger.log(f"created {min(created, args.num_samples)} samples")

    # Stack and slice to requested count.
    arr = np.concatenate(all_images, axis=0)[: args.num_samples]
    preds = np.concatenate(all_preds, axis=0)[: args.num_samples]
    if args.class_cond:
        label_arr = np.concatenate(all_labels, axis=0)[: args.num_samples]

    # Save samples.
    if dist.get_rank() == 0:
        shape_str = "x".join([str(x) for x in arr.shape])
        out_path = os.path.join(logger.get_dir(), f"inpainting_samples_{shape_str}.npz")
        logger.log(f"saving samples to {out_path}")
        if args.class_cond:
            np.savez(out_path, arr, label_arr)
        else:
            np.savez(out_path, arr)

        # Compute metrics (FID, IS) and save.
        logger.log("computing metrics (FID, IS)...")
        fid_stats = fid_is.get_statistics(preds, -1)
        fid = ref_fid_stats.frechet_distance(fid_stats)
        IS = fid_is.get_inception_score(preds)

        metrics = {"FID": float(fid), "IS": float(IS)}
        metrics_path = os.path.join(logger.get_dir(), "metrics_inpainting.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.log(f"metrics saved to {metrics_path}: {metrics}")

    dist.barrier()
    logger.log("inpainting complete")


def create_argparser():
    defaults = dict(
        training_mode="consistency_distillation",  # or "edm", "consistency_training"
        generator="determ",
        clip_denoised=True,
        num_samples=10000,
        batch_size=16,
        steps=40,
        model_path="",
        seed=42,
        ts="",  # e.g., "0,22,39"
        ref_batch="",  # path to reference stats npz (mu/sigma/...); required for metrics
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()