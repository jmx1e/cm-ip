import argparse
import os
import numpy as np

from cm import dist_util, logger
from cm.image_datasets import load_data
from evaluations.th_evaluator import FIDAndIS


def main():
    parser = argparse.ArgumentParser()
    # Default to validation/test split for fairness
    parser.add_argument("--data_dir", default="data/lsun_val")
    parser.add_argument("--image_size", type=int, required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--class_cond", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--num_samples", type=int, default=50000)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    dist_util.setup_dist()
    logger.configure()

    loader = load_data(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        class_cond=args.class_cond,
    )
    evaluator = FIDAndIS()
    preds, spatial_preds, clip_preds, _ = evaluator.get_activations(
        data=loader,
        num_samples=args.num_samples,
        global_batch_size=args.batch_size,
        pr_samples=0,
    )
    if evaluator.is_root:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fid_stats = evaluator.get_statistics(preds, -1)
        spatial_stats = evaluator.get_statistics(spatial_preds, -1)
        clip_stats = evaluator.get_statistics(clip_preds, -1)
        np.savez(
            args.out,
            mu=fid_stats.mu,
            sigma=fid_stats.sigma,
            mu_s=spatial_stats.mu,
            sigma_s=spatial_stats.sigma,
            mu_clip=clip_stats.mu,
            sigma_clip=clip_stats.sigma,
        )
        logger.log(f"saved reference stats to {args.out}")


if __name__ == "__main__":
    main()