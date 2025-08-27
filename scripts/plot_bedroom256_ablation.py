# Minimal seaborn plotter: dual-axis FID + LPIPS vs NFE for bedroom256 models.
import argparse
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fid_csv", default="outputs/metrics/fid.csv")
    ap.add_argument("--lpips_csv", default="outputs/metrics/lpips.csv")
    ap.add_argument("--task", default="inpainting")
    ap.add_argument("--out", default="outputs/metrics/bedroom256_ablation.png")
    args = ap.parse_args()

    # Load CSVs
    if not (os.path.isfile(args.fid_csv) and os.path.isfile(args.lpips_csv)):
        raise SystemExit("Missing fid.csv or lpips.csv; run the aggregators first.")

    df_fid = pd.read_csv(args.fid_csv)
    df_lp = pd.read_csv(args.lpips_csv)

    # Normalize columns
    # Some versions may title-case columns; handle both.
    fid_col = "fid" if "fid" in df_fid.columns else ("FID" if "FID" in df_fid.columns else None)
    lp_col = "LPIPS_mean" if "LPIPS_mean" in df_lp.columns else ("lpips_mean" if "lpips_mean" in df_lp.columns else None)
    if fid_col is None or lp_col is None:
        raise SystemExit("Could not find expected columns: fid in fid.csv, LPIPS_mean in lpips.csv")

    # Filter bedroom256 models and task
    keep_models = ["ct_bedroom256", "cd_bedroom256_lpips", "cd_bedroom256_l2"]
    df_fid = df_fid[df_fid["model_name"].isin(keep_models)]
    df_lp = df_lp[df_lp["model_name"].isin(keep_models)]
    if "task" in df_fid.columns:
        df_fid = df_fid[df_fid["task"] == args.task]
    if "task" in df_lp.columns:
        df_lp = df_lp[df_lp["task"] == args.task]

    # Coerce NFE to int
    # nfe may be a string in CSV; ensure int for plotting
    def to_int(s):
        try:
            return int(s)
        except Exception:
            return pd.NA
    df_fid["NFE"] = df_fid["nfe"].apply(to_int)
    df_lp["NFE"] = df_lp["nfe"].apply(to_int)
    df_fid = df_fid.dropna(subset=["NFE"])
    df_lp = df_lp.dropna(subset=["NFE"])

    # Deduplicate by averaging across duplicate runs of the same (model, NFE)
    gfid = (df_fid.groupby(["model_name", "NFE"], as_index=False)[fid_col].mean())
    glp = (df_lp.groupby(["model_name", "NFE"], as_index=False)[lp_col].mean())

    # Map labels for legend
    label_map = {
        "ct_bedroom256": "CT",
        "cd_bedroom256_lpips": "CD (LPIPS)",
        "cd_bedroom256_l2": "CD (L2)",
    }
    gfid["label"] = gfid["model_name"].map(label_map)
    glp["label"] = glp["model_name"].map(label_map)

    # Sort by NFE for clean lines
    gfid = gfid.sort_values(["label", "NFE"])
    glp = glp.sort_values(["label", "NFE"])

    # Plot
    sns.set(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    palette = {
        "CT": "#1f77b4",
        "CD (LPIPS)": "#ff7f0e",
        "CD (L2)": "#2ca02c",
    }

    # FID on primary axis
    for label in ["CT", "CD (LPIPS)", "CD (L2)"]:
        sub = gfid[gfid["label"] == label]
        if not sub.empty:
            ax1.plot(sub["NFE"], sub[fid_col], label=f"{label} (FID)", color=palette[label], linestyle="-", marker="o", alpha=0.9)

    # LPIPS on secondary axis (match colors; dashed)
    for label in ["CT", "CD (LPIPS)", "CD (L2)"]:
        sub = glp[glp["label"] == label]
        if not sub.empty:
            ax2.plot(sub["NFE"], sub[lp_col], label=f"{label} (LPIPS)", color=palette[label], linestyle="--", marker="s", alpha=0.9)

    ax1.set_xlabel("Number of function evaluations (NFE)")
    ax1.set_ylabel("FID (lower is better)")
    ax2.set_ylabel("LPIPS (lower is better)")
    ax1.set_title("Bedroom-256 ablation: FID and LPIPS vs NFE (inpainting)")

    # Build a combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()