"""
PyTorch-based script for evaluating LPIPS perceptual similarity metric.

Function:
    - Computes LPIPS (Learned Perceptual Image Patch Similarity) between generated samples and ground truth images.
    - Uses the PIQ LPIPS implementation (same as training in cm/karras_diffusion.py).

Inputs:
    - --samples_npz: Path(s) to .npz files containing generated samples (arr_0) and ground truth pairs (gt).
    - --lpips_net: LPIPS backbone network (alex/vgg/squeeze). Default matches training.
    - Additional options: --batch_size, --out_csv, --tag, etc.

Outputs:
    - Prints LPIPS score to stdout.
    - Optionally writes results to a CSV file (--out_csv).
"""

import argparse
import csv
import os
import time
import numpy as np
import torch as th
import torch.nn.functional as F
from piq import LPIPS
import inspect


def nhwc_uint8_to_nchw_float_m1p1(x: np.ndarray) -> th.Tensor:
    t = th.from_numpy(x).permute(0, 3, 1, 2).float()
    t = t / 127.5 - 1.0
    return t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples_npz", required=True, help="npz with arr_0 (samples) and gt (ground-truth)")
    parser.add_argument("--batch_size", type=int, default=128)
    # Match training default (PIQ LPIPS default backbone is 'alex')
    parser.add_argument("--lpips_net", default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--tag", default="", help="optional identifier for CSV (e.g., model/dataset)")
    args = parser.parse_args()

    obj = np.load(args.samples_npz)
    if "arr_0" not in obj or "gt" not in obj:
        raise ValueError("npz must contain 'arr_0' (samples) and 'gt' (ground-truth)")

    x = nhwc_uint8_to_nchw_float_m1p1(obj["arr_0"])
    gt = nhwc_uint8_to_nchw_float_m1p1(obj["gt"])
    assert x.shape == gt.shape, f"shape mismatch: {x.shape} vs {gt.shape}"
    n = x.shape[0]

    # PIQ expects inputs in [0,1]; training also rescales (x+1)/2 and upsamples to 224 if <256
    x = (x + 1.0) / 2.0
    gt = (gt + 1.0) / 2.0
    if x.shape[-1] < 256:
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        gt = F.interpolate(gt, size=224, mode="bilinear", align_corners=False)

    dev = th.device("cuda" if th.cuda.is_available() else "cpu")

    # Build PIQ LPIPS in a version-robust way (keep CLI/outputs unchanged).
    def build_piq_lpips(net_name: str, device: th.device):
        params = set(inspect.signature(LPIPS.__init__).parameters.keys())
        kwargs = {}
        if "net_type" in params:
            kwargs["net_type"] = net_name
        elif "net" in params:
            kwargs["net"] = net_name
        elif "backbone" in params:
            kwargs["backbone"] = net_name
        # Only pass kwargs supported by the installed PIQ
        if "replace_pooling" in params:
            kwargs["replace_pooling"] = True
        if "reduction" in params:
            kwargs["reduction"] = "none"
        model = LPIPS(**kwargs).to(device).eval()
        return model

    loss_fn = build_piq_lpips(args.lpips_net, dev)

    vals = []
    with th.no_grad():
        for i in range(0, n, args.batch_size):
            xb = x[i : i + args.batch_size].to(dev)
            gtb = gt[i : i + args.batch_size].to(dev)
            d = loss_fn(xb, gtb).view(-1).float().cpu().numpy()
            vals.append(d)
    vals = np.concatenate(vals, axis=0)
    mean, std = float(vals.mean()), float(vals.std())

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    header = ["timestamp", "tag", "samples_npz", "num_pairs", "LPIPS_mean", "LPIPS_std", "lpips_net"]
    row = [int(time.time()), args.tag, args.samples_npz, int(n), mean, std, args.lpips_net]
    write_header = not os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        w.writerow(row)
    print(f"LPIPS({args.lpips_net}) mean={mean:.6f} std={std:.6f} (n={n}). Wrote {args.out_csv}")


if __name__ == "__main__":
    main()