# example usage

# python evaluations/build_ref_batch.py \
#   --data_dir data/lsun_val \
#   --image_size 256 \
#   --class_cond False \
#   --batch_size 64 \
#   --num_samples 300 \
#   --out outputs/ref_batches/bedroom256_val.npz

import argparse
import os
import numpy as np
import torch as th
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

from cm import dist_util, logger
from cm.image_datasets import load_data


def compute_statistics(features):
    """Compute mean and covariance from features."""
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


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

    # Use torch-fidelity's InceptionV3 for feature extraction
    device = 'cuda' if th.cuda.is_available() else 'cpu'
    extractor = FeatureExtractorInceptionV3(
        name='inception-v3-compat',
        features_list=['2048'],
        feature_extractor_weights_path=None
    ).to(device).eval()

    # Extract features from reference dataset
    features_list = []
    processed_samples = 0
    
    logger.log(f"Extracting features from {args.num_samples} samples...")
    
    with th.no_grad():
        for batch_data in loader:
            if processed_samples >= args.num_samples:
                break
            
            # Handle different loader return formats
            if len(batch_data) == 3:
                batch, cond, _ = batch_data
            elif len(batch_data) == 2:
                batch, cond = batch_data
            else:
                batch = batch_data[0]
                cond = {}
                
            # Convert from [-1, 1] to [0, 255] uint8 for torch-fidelity
            # torch-fidelity expects NCHW uint8 tensors with values [0, 255]
            batch_tensor = ((batch + 1.0) * 127.5).clamp(0, 255).to(th.uint8)
            batch_tensor = batch_tensor.to(device)
            
            # Handle both tuple and dict return formats from extractor
            features_output = extractor(batch_tensor)
            if isinstance(features_output, dict):
                features = features_output['2048']
            elif isinstance(features_output, tuple):
                # Usually the first element is the 2048-dim features
                features = features_output[0]
            else:
                features = features_output
                
            features_list.append(features.cpu().numpy())
            
            processed_samples += batch.shape[0]
            if processed_samples % 1000 == 0:
                logger.log(f"Processed {processed_samples}/{args.num_samples} samples")

    # Compute statistics
    features = np.concatenate(features_list, axis=0)[:args.num_samples]
    mu, sigma = compute_statistics(features)
    
    # For compatibility with existing pipeline, we'll only save the main FID stats
    # The original saved mu_s, sigma_s, mu_clip, sigma_clip but we'll focus on the core FID
    logger.log(f"Computing statistics from {features.shape[0]} samples")
    
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(
        args.out,
        mu=mu,
        sigma=sigma,
        # For backward compatibility, duplicate the stats
        mu_s=mu,
        sigma_s=sigma,
        mu_clip=mu,
        sigma_clip=sigma,
    )
    logger.log(f"Saved reference stats to {args.out}")


if __name__ == "__main__":
    main()