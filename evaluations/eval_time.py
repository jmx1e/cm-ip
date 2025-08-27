import argparse
import csv
import glob
import os
import time
import numpy as np

from cm import logger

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
    parser.add_argument("--samples_root", default="outputs/samples")
    parser.add_argument("--out_csv", default="outputs/metrics/time.csv")
    args, _ = parser.parse_known_args()

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    existing = load_existing_keys(args.out_csv)

    logger.configure()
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
                    try:
                        obj = np.load(samples_path)
                    except Exception as e:
                        logger.log(f"skip (failed to load): {samples_path} ({e})")
                        continue

                    if "arr_0" not in obj:
                        logger.log(f"skip (no arr_0): {samples_path}")
                        continue
                    n = int(obj["arr_0"].shape[0])

                    # Prefer explicit timing keys
                    t_total = obj.get("time_total_sec", None)
                    t_per = obj.get("time_per_sample_sec", None)

                    # Fallback: derive per-sample if only total exists
                    if t_per is None and t_total is not None and n > 0:
                        t_per = float(t_total) / float(n)

                    if t_total is None and t_per is None:
                        logger.log(f"skip (no timing keys): {samples_path}")
                        continue

                    rows.append({
                        "timestamp": int(time.time()),
                        "task": task,
                        "model_name": model_name,
                        "nfe": nfe,
                        "num_samples": n,
                        "time_total_sec": float(t_total) if t_total is not None else "",
                        "time_per_sample_sec": float(t_per) if t_per is not None else "",
                        "samples_npz": samples_path,  # internal for dedupe
                    })
                    logger.log(f"[TIME] {task} | {model_name} | nfe={nfe} | n={n} | "
                               f"total={rows[-1]['time_total_sec']}s | per={rows[-1]['time_per_sample_sec']}s")

    # Write CSV (dedupe-aware)
    write_header = not os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:
        fieldnames = ["timestamp", "task", "model_name", "nfe", "num_samples", "time_total_sec", "time_per_sample_sec", "samples_npz"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        for row in rows:
            existing.add((row["task"], row["model_name"], row["nfe"], row["samples_npz"]))
            w.writerow(row)

    logger.log(f"Wrote {len(rows)} rows to {args.out_csv}")

if __name__ == "__main__":
    main()