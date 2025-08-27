"""
PyTorch-based script for evaluating FID (Fréchet Inception Distance) using torch-fidelity.

Function:
    - Computes FID between generated samples and a reference dataset using torch-fidelity's InceptionV3 implementation.

Inputs:
    - --samples_npz: Path to .npz file containing generated samples (arr_0).
    - --ref_batch: Path to reference statistics .npz file (contains mu, sigma).
    - Additional options: --batch_size, --out_csv, --tag.

Outputs:
    - Prints FID to stdout.
    - Appends results to a CSV file (--out_csv).

Usage:
    # Task-agnostic: pass any "<task>_samples_*.npz" written by scripts/inverse_sample.py
    python evaluations/eval_fid.py --samples_npz samples/imagenet64/*_samples_*.npz --ref_batch ref_batches/imagenet64_val.npz --batch_size 512 --out_csv metrics/fid_imagenet64.csv --tag imagenet64_ct
"""

import argparse
import csv
import os
import time
import numpy as np
import torch as th
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from scipy import linalg

from cm import logger


def nhwc_uint8_to_nchw_float_m1p1(x: np.ndarray) -> th.Tensor:
    t = th.from_numpy(x).permute(0, 3, 1, 2).float()
    t = t / 127.5 - 1.0
    return t


def nhwc_uint8_to_nchw_uint8(x_np):
    t = th.from_numpy(x_np)
    if t.dtype != th.uint8:
        t = t.clamp(0, 255).to(th.uint8)
    return t.permute(0, 3, 1, 2).contiguous()


def calculate_fid_from_stats(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Calculate FID between two sets of statistics."""
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    if np.iscomplexobj(covmean):
        covmean = covmean.real
        
    tr_covmean = np.trace(covmean)
    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    return fid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples_npz", required=True, help="npz with arr_0 (samples)")
    parser.add_argument("--ref_batch", required=True, help="reference stats npz (mu, sigma, ...)")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--tag", default="", help="optional identifier for CSV (e.g., model/dataset)")
    args = parser.parse_args()

    logger.configure()

    # Load samples
    obj = np.load(args.samples_npz)
    if "arr_0" not in obj:
        raise ValueError("samples npz must contain 'arr_0'")
    samples = obj["arr_0"]
    n = samples.shape[0]

    # Load reference statistics
    ref_obj = np.load(args.ref_batch)
    if "mu" not in ref_obj or "sigma" not in ref_obj:
        raise ValueError("reference batch must contain 'mu' and 'sigma'")
    ref_mu, ref_sigma = ref_obj["mu"], ref_obj["sigma"]

    # Use torch-fidelity's InceptionV3 for feature extraction
    device = 'cuda' if th.cuda.is_available() else 'cpu'
    extractor = FeatureExtractorInceptionV3(
        name='inception-v3-compat',
        features_list=['2048'],
        feature_extractor_weights_path=None
    ).to(device).eval()
    
    # Extract features from samples
    features_list = []
    with th.no_grad():
        for i in range(0, n, args.batch_size):
            batch = samples[i : i + args.batch_size]
            # Convert from NHWC uint8 [0,255] to NCHW uint8 [0,255] for torch-fidelity
            batch_tensor = nhwc_uint8_to_nchw_uint8(batch).to(device)

            features_out = extractor(batch_tensor)
            if isinstance(features_out, dict):
                features = features_out['2048']
            elif isinstance(features_out, (tuple, list)):
                features = features_out[0]
            else:
                features = features_out

            features_list.append(features.cpu().numpy())
    
    # Compute statistics for samples
    features = np.concatenate(features_list, axis=0)
    sample_mu = np.mean(features, axis=0)
    sample_sigma = np.cov(features, rowvar=False)
    
    # Calculate FID
    fid = calculate_fid_from_stats(ref_mu, ref_sigma, sample_mu, sample_sigma)
    
    # Save results (same format as original)
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    header = ["timestamp", "tag", "samples_npz", "ref_batch", "num_samples", "FID"]
    row = [int(time.time()), args.tag, args.samples_npz, args.ref_batch, int(n), float(fid)]
    write_header = not os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        w.writerow(row)
    
    logger.log(f"FID={fid:.6f} (n={n}). Wrote {args.out_csv}")


if __name__ == "__main__":
    main()