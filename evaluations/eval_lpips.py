"""
Sample usage:
python evaluations/eval_lpips.py --lpips_net vgg

Aggregate LPIPS across all runs under outputs/samples and write outputs/metrics/lpips.csv.

New behavior:
  - Walks outputs/samples/<task>/<model_name>/<nfe>/ for samples_*.npz files that contain gt.
  - Deduplicates rows on (task, model_name, nfe, samples_file).

Backward compatibility:
  - Accepts legacy args (--samples_npz, --batch_size, --lpips_net, --out_csv, --tag), but aggregates across all runs.
"""

import argparse
import csv
import os
import time
import glob
import numpy as np
import torch as th
import torch.nn.functional as F
from piq import LPIPS
import inspect


def nhwc_uint8_to_nchw_float_m1p1(x: np.ndarray) -> th.Tensor:
    t = th.from_numpy(x).to(th.float32) / 127.5 - 1.0
    return t.permute(0, 3, 1, 2).contiguous()


def build_piq_lpips(net_name: str, device: th.device):
    params = set(inspect.signature(LPIPS.__init__).parameters.keys())
    kwargs = {}
    if "net_type" in params:
        kwargs["net_type"] = net_name
    elif "net" in params:
        kwargs["net"] = net_name
    elif "backbone" in params:
        kwargs["backbone"] = net_name
    if "replace_pooling" in params:
        kwargs["replace_pooling"] = True
    if "reduction" in params:
        kwargs["reduction"] = "none"
    model = LPIPS(**kwargs).to(device).eval()
    return model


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
    parser.add_argument("--out_csv", default="outputs/metrics/lpips.csv")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lpips_net", default="alex", choices=["alex", "vgg", "squeeze"])

    # Legacy args (ignored or optional for compatibility)
    parser.add_argument("--samples_npz", default="", help="ignored (aggregator mode)")
    parser.add_argument("--tag", default="", help="ignored (aggregator mode)")
    args, _ = parser.parse_known_args()

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    existing = load_existing_keys(args.out_csv)

    dev = th.device("cuda" if th.cuda.is_available() else "cpu")
    loss_fn = build_piq_lpips(args.lpips_net, dev)

    rows = []
    # Walk outputs/samples/<task>/<model>/<nfe>/samples_*.npz
    for task_dir in sorted(glob.glob(os.path.join(args.samples_root, "*"))):
        task = os.path.basename(task_dir)
        for model_dir in sorted(glob.glob(os.path.join(task_dir, "*"))):
            model_name = os.path.basename(model_dir)
            for nfe_dir in sorted(glob.glob(os.path.join(model_dir, "*"))):
                nfe = os.path.basename(nfe_dir)
                for samples_path in sorted(glob.glob(os.path.join(nfe_dir, "samples_*.npz"))):
                    key = (task, model_name, nfe, samples_path)
                    if key in existing:
                        continue
                    obj = np.load(samples_path)
                    if "arr_0" not in obj or "gt" not in obj:
                        # Only evaluate LPIPS when GT is available (inverse tasks)
                        continue
                    x = nhwc_uint8_to_nchw_float_m1p1(obj["arr_0"])
                    gt = nhwc_uint8_to_nchw_float_m1p1(obj["gt"])
                    assert x.shape == gt.shape, f"shape mismatch: {x.shape} vs {gt.shape}"
                    n = x.shape[0]

                    vals = []
                    with th.no_grad():
                        xb = None
                        gtb = None
                        for i in range(0, n, args.batch_size):
                            xb = x[i : i + args.batch_size].to(dev)
                            gtb = gt[i : i + args.batch_size].to(dev)
                            d = loss_fn(xb, gtb).view(-1).float().cpu().numpy()
                            vals.append(d)
                    vals = np.concatenate(vals, axis=0)
                    mean, std = float(vals.mean()), float(vals.std())

                    rows.append({
                        "timestamp": int(time.time()),
                        "task": task,
                        "model_name": model_name,
                        "nfe": nfe,
                        "num_pairs": int(n),
                        "lpips_net": args.lpips_net,
                        "LPIPS_std": std,
                        "LPIPS_mean": mean,
                        "samples_npz": samples_path,  # internal for dedupe
                    })
                    print(f"[LPIPS] {task} | {model_name} | nfe={nfe} | n={n} | mean={mean:.6f} std={std:.6f}")

    # Write CSV (dedupe-aware)
    write_header = not os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:
        fieldnames = ["timestamp", "task", "model_name", "nfe", "num_pairs", "lpips_net", "LPIPS_std", "LPIPS_mean", "samples_npz"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        for row in rows:
            existing.add((row["task"], row["model_name"], row["nfe"], row["samples_npz"]))
            w.writerow(row)

    print(f"Wrote {len(rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()