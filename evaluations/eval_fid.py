"""
Sample usage:
python evaluations/eval_fid.py

Aggregate FID across all runs under outputs/samples and write outputs/metrics/fid.csv.

New behavior:
  - Walks outputs/samples/<task>/<model_name>/<nfe>/ for samples_*.npz files.
  - Infers dataset tag from model_name (e.g., imagenet64, bedroom256, cat256).
  - Loads ref stats from outputs/ref_batches/<dataset_tag>_val.npz.
  - Deduplicates rows on (task, model_name, nfe, samples_file).

Backward compatibility:
  - Accepts legacy args (--samples_npz, --ref_batch, --batch_size, --tag, --out_csv), but ignores them.
"""

import argparse
import csv
import os
import time
import glob
import numpy as np
import torch as th
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from scipy import linalg  # added

from cm import logger

def nhwc_uint8_to_nchw_uint8(x: np.ndarray) -> th.Tensor:
    return th.from_numpy(x).permute(0, 3, 1, 2).contiguous()

def calculate_fid_from_stats(mu1, sigma1, mu2, sigma2):
    # Ensure float64 for stability and use SciPy sqrtm
    mu1 = np.atleast_1d(mu1).astype(np.float64)
    mu2 = np.atleast_1d(mu2).astype(np.float64)
    sigma1 = np.atleast_2d(sigma1).astype(np.float64)
    sigma2 = np.atleast_2d(sigma2).astype(np.float64)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        eps = 1e-6
        offset = np.eye(sigma1.shape[0]) * eps
        covmean, _ = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(fid)

def infer_dataset_tag(model_name: str):
    for tag in ("imagenet64", "bedroom256", "cat256"):
        if tag in model_name:
            return tag
    return None

def load_existing_keys(csv_path: str):
    keys = set()
    if os.path.exists(csv_path):
        with open(csv_path, "r") as f:
            r = csv.DictReader(f)
            for row in r:
                keys.add((row["task"], row["model_name"], row["nfe"], row.get("samples_npz", "")))
    return keys

def main():
    parser = argparse.ArgumentParser()
    # New optional controls
    parser.add_argument("--samples_root", default="outputs/samples")
    parser.add_argument("--ref_root", default="outputs/ref_batches")
    parser.add_argument("--out_csv", default="outputs/metrics/fid.csv")
    parser.add_argument("--batch_size", type=int, default=256)

    # Legacy args (ignored, for compatibility with launch scripts)
    parser.add_argument("--samples_npz", default="", help="ignored (aggregator mode)")
    parser.add_argument("--ref_batch", default="", help="ignored (aggregator mode)")
    parser.add_argument("--tag", default="", help="ignored (aggregator mode)")
    args, _ = parser.parse_known_args()

    logger.configure()

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    existing = load_existing_keys(args.out_csv)

    # Prepare feature extractor
    device = 'cuda' if th.cuda.is_available() else 'cpu'
    extractor = FeatureExtractorInceptionV3(
        name='inception-v3-compat',
        features_list=['2048'],
        feature_extractor_weights_path=None
    ).to(device).eval()

    rows = []
    # Walk outputs/samples/<task>/<model>/<nfe>/samples_*.npz
    for task_dir in sorted(glob.glob(os.path.join(args.samples_root, "*"))):
        task = os.path.basename(task_dir)
        for model_dir in sorted(glob.glob(os.path.join(task_dir, "*"))):
            model_name = os.path.basename(model_dir)
            dataset_tag = infer_dataset_tag(model_name)
            if dataset_tag is None:
                logger.log(f"skip (unknown dataset tag): {model_name}")
                continue
            ref_path = os.path.join(args.ref_root, f"{dataset_tag}_val.npz")
            if not os.path.exists(ref_path):
                logger.log(f"skip (missing ref stats): {ref_path}")
                continue

            ref_obj = np.load(ref_path)
            mu_ref, sigma_ref = ref_obj["mu"], ref_obj["sigma"]

            for nfe_dir in sorted(glob.glob(os.path.join(model_dir, "*"))):
                nfe = os.path.basename(nfe_dir)
                for samples_path in sorted(glob.glob(os.path.join(nfe_dir, "samples_*.npz"))):
                    key = (task, model_name, nfe, samples_path)
                    if key in existing:
                        continue

                    obj = np.load(samples_path)
                    if "arr_0" not in obj:
                        logger.log(f"skip (no arr_0): {samples_path}")
                        continue
                    samples = obj["arr_0"]
                    n = int(samples.shape[0])

                    # Extract features
                    features_list = []
                    with th.no_grad():
                        for i in range(0, n, args.batch_size):
                            batch = samples[i : i + args.batch_size]
                            batch_tensor = nhwc_uint8_to_nchw_uint8(batch).to(device)
                            feats_out = extractor(batch_tensor)
                            if isinstance(feats_out, dict):
                                feats = feats_out['2048']
                            elif isinstance(feats_out, (tuple, list)):
                                feats = feats_out[0]
                            else:
                                feats = feats_out
                            features_list.append(feats.cpu().numpy())
                    features = np.concatenate(features_list, axis=0)
                    mu_s = np.mean(features, axis=0)
                    sigma_s = np.cov(features, rowvar=False)
                    fid = calculate_fid_from_stats(mu_ref, sigma_ref, mu_s, sigma_s)

                    rows.append({
                        "timestamp": int(time.time()),
                        "task": task,
                        "model_name": model_name,
                        "ref_batch_path": ref_path,
                        "nfe": nfe,
                        "num_samples": n,
                        "FID": float(fid),
                        "samples_npz": samples_path,  # internal for dedupe
                    })
                    logger.log(f"[FID] {task} | {model_name} | nfe={nfe} | n={n} | fid={fid:.4f}")

    # Write CSV (dedupe-aware)
    write_header = not os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:
        fieldnames = ["timestamp", "task", "model_name", "ref_batch_path", "nfe", "num_samples", "FID", "samples_npz"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        for row in rows:
            # Also append to 'existing' to avoid duplicates if re-run within same process
            existing.add((row["task"], row["model_name"], row["nfe"], row["samples_npz"]))
            w.writerow(row)

    logger.log(f"Wrote {len(rows)} rows to {args.out_csv}")

if __name__ == "__main__":
    main()