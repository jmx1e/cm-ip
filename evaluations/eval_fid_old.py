"""
PyTorch-based script for evaluating FID (Fréchet Inception Distance).

Function:
    - Computes FID between generated samples and a reference dataset using PyTorch InceptionV3 features.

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

from cm import logger
from evaluations.th_evaluator import FIDAndIS


def nhwc_uint8_to_nchw_float_m1p1(x: np.ndarray) -> th.Tensor:
    t = th.from_numpy(x).permute(0, 3, 1, 2).float()
    t = t / 127.5 - 1.0
    return t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples_npz", required=True, help="npz with arr_0 (samples)")
    parser.add_argument("--ref_batch", required=True, help="reference stats npz (mu, sigma, ...)")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--tag", default="", help="optional identifier for CSV (e.g., model/dataset)")
    args = parser.parse_args()

    logger.configure()

    obj = np.load(args.samples_npz)
    if "arr_0" not in obj:
        raise ValueError("samples npz must contain 'arr_0'")
    samples = obj["arr_0"]
    n = samples.shape[0]

    evaluator = FIDAndIS()
    evaluator.set_ref_batch(args.ref_batch)
    ref_fid_stats, _, _ = evaluator.get_ref_batch(args.ref_batch)

    preds_list = []
    with th.no_grad():
        for i in range(0, n, args.batch_size):
            batch = nhwc_uint8_to_nchw_float_m1p1(samples[i : i + args.batch_size])
            pred, _, _, _, _ = evaluator.get_preds(batch)
            preds_list.append(pred.cpu().numpy())
    preds = np.concatenate(preds_list, axis=0)
    fid_stats = evaluator.get_statistics(preds, -1)
    fid = ref_fid_stats.frechet_distance(fid_stats)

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