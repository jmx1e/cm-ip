import argparse
import os
import re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter  # added
import numpy as np

PALETTE = {
    "EDM": "#9467bd",
    "CT": "#1f77b4",
    "CD (LPIPS)": "#ff7f0e",
    "CD (L2)": "#2ca02c",
}

DISPLAY_ORDER = ["EDM", "CT", "CD (LPIPS)", "CD (L2)"]

def map_label(model_name: str):
    if pd.isna(model_name):
        return None
    s = str(model_name).lower()
    if "edm" in s and "bedroom256" in s:
        return "EDM"
    if s.startswith("ct_") or "ct_bedroom256" in s:
        return "CT"
    if "cd_" in s and "lpips" in s:
        return "CD (LPIPS)"
    if "cd_" in s and ("l2" in s or "mse" in s):
        return "CD (L2)"
    # explicit fallbacks
    m = {
        "edm_bedroom256_ema": "EDM",
        "edm_bedroom256": "EDM",
        "ct_bedroom256": "CT",
        "cd_bedroom256_lpips": "CD (LPIPS)",
        "cd_bedroom256_l2": "CD (L2)",
    }
    return m.get(model_name, None)

def add_nfe(df: pd.DataFrame) -> pd.DataFrame:
    # Try common NFE column names first
    for c in ["NFE", "nfe", "K", "k", "steps_eval", "n_steps", "nfe_eval"]:
        if c in df.columns:
            df["NFE"] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
            return df
    # Fallback: parse from a path-like column
    for c in ["out_dir", "samples_path", "path", "out_path", "samples_npz", "npz_path"]:
        if c in df.columns:
            def parse_nfe(s):
                if not isinstance(s, str):
                    return pd.NA
                parts = [p for p in s.split("/") if p]
                for p in reversed(parts):
                    if p.isdigit():
                        return int(p)
                m = re.findall(r"(\d+)", s)
                return int(m[-1]) if m else pd.NA
            df["NFE"] = df[c].apply(parse_nfe).astype("Int64")
            return df
    df["NFE"] = pd.NA
    return df

def extract_time_per_sample_sec(df: pd.DataFrame) -> pd.Series:
    # Prefer per-sample seconds columns
    sec_cols = [
        "seconds_per_sample","sec_per_sample","time_per_sample_sec","time_per_sample",
        "avg_time_per_sample_sec","avg_time_per_sample","mean_sec_per_sample",
        "mean_time_per_sample_sec","mean_time_per_sample",
        "sec_per_image","seconds_per_image","time_per_image","time_image_sec",
    ]
    for c in sec_cols:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            return s
    # ms per sample -> convert to sec
    ms_cols = ["ms_per_sample","milliseconds_per_sample","ms_per_image","avg_ms_per_image","avg_ms_per_sample"]
    for c in ms_cols:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce") / 1000.0
            return s
    # Fallback: total seconds / num_samples
    total_sec_cols = [
        "total_seconds","total_time_sec","runtime_sec_total","elapsed_seconds",
        "time_total_sec","time_sec_total","seconds_total","duration_sec","wall_sec","sum_time_sec","time_sec",
    ]
    total = None
    for c in total_sec_cols:
        if c in df.columns:
            total = pd.to_numeric(df[c], errors="coerce")
            break
    if total is None and "total_milliseconds" in df.columns:
        total = pd.to_numeric(df["total_milliseconds"], errors="coerce") / 1000.0
    n_cols = ["num_samples","num_images","n_samples","nsamples"]
    n = None
    for c in n_cols:
        if c in df.columns:
            n = pd.to_numeric(df[c], errors="coerce")
            break
    if total is not None and n is not None:
        with pd.option_context('mode.use_inf_as_na', True):
            return total / n
    return pd.Series([pd.NA] * len(df), index=df.index, dtype="float64")

def load_and_prepare(fid_csv, lpips_csv, time_csv, task):
    # Load CSVs
    if not (os.path.isfile(fid_csv) and os.path.isfile(lpips_csv) and os.path.isfile(time_csv)):
        raise SystemExit("Missing one or more CSVs; expected fid.csv, lpips.csv, time.csv")
    df_fid = pd.read_csv(fid_csv)
    df_lp = pd.read_csv(lpips_csv)
    df_tm = pd.read_csv(time_csv)

    # Column normalization: NFE, model label, task filter
    for df in (df_fid, df_lp, df_tm):
        df = add_nfe(df)
    df_fid = add_nfe(df_fid)
    df_lp = add_nfe(df_lp)
    df_tm = add_nfe(df_tm)

    # Filter by task if present
    if "task" in df_fid.columns:
        df_fid = df_fid[df_fid["task"] == task]
    if "task" in df_lp.columns:
        df_lp = df_lp[df_lp["task"] == task]
    if "task" in df_tm.columns:
        df_tm = df_tm[df_tm["task"] == task]

    # Model label mapping
    model_col = "model_name" if "model_name" in df_fid.columns else ("model" if "model" in df_fid.columns else None)
    if model_col is None:
        # Try to infer per-CSV
        for df in (df_fid, df_lp, df_tm):
            if "model_name" in df.columns: model_col = "model_name"; break
            if "model" in df.columns: model_col = "model"; break
    if model_col is None:
        raise SystemExit("Could not find model_name/model column in CSVs.")

    for df in (df_fid, df_lp, df_tm):
        df["label"] = df[model_col].apply(map_label)

    allowed = set(DISPLAY_ORDER)
    df_fid = df_fid[df_fid["label"].isin(allowed)]
    df_lp  = df_lp[df_lp["label"].isin(allowed)]
    df_tm  = df_tm[df_tm["label"].isin(allowed)]

    # Metric columns
    fid_col = "fid" if "fid" in df_fid.columns else ("FID" if "FID" in df_fid.columns else None)
    if fid_col is None:
        raise SystemExit("Could not find fid or FID in fid.csv")

    lp_col = "LPIPS_mean" if "LPIPS_mean" in df_lp.columns else ("lpips_mean" if "lpips_mean" in df_lp.columns else None)
    if lp_col is None:
        raise SystemExit("Could not find LPIPS_mean or lpips_mean in lpips.csv")

    # Time per sample (seconds)
    df_tm["time_per_sample_sec"] = extract_time_per_sample_sec(df_tm)

    # Coerce and drop NA NFE
    for df in (df_fid, df_lp, df_tm):
        df["NFE"] = pd.to_numeric(df["NFE"], errors="coerce")
        df.dropna(subset=["NFE"], inplace=True)
        df["NFE"] = df["NFE"].astype(int)

    # Group-average duplicates by (label, NFE)
    gfid = df_fid.groupby(["label", "NFE"], as_index=False)[fid_col].mean().rename(columns={fid_col: "FID"})
    glp  = df_lp.groupby(["label", "NFE"], as_index=False)[lp_col].mean().rename(columns={lp_col: "LPIPS"})
    gtm  = df_tm.groupby(["label", "NFE"], as_index=False)["time_per_sample_sec"].mean().rename(columns={"time_per_sample_sec": "Time_sec_per_sample"})

    # Sort
    gfid.sort_values(["label", "NFE"], inplace=True)
    glp.sort_values(["label", "NFE"], inplace=True)
    gtm.sort_values(["label", "NFE"], inplace=True)

    return gfid, glp, gtm

def lineplot_metric(df, ycol, out_path, title, ylabel):
    sns.set(style="whitegrid")
    plt.figure(figsize=(8.5, 5))
    for label in DISPLAY_ORDER:
        sub = df[df["label"] == label]
        if not sub.empty:
            plt.plot(sub["NFE"], sub[ycol], label=label, color=PALETTE[label], marker="o", alpha=0.95)
    # Use corrected NFE definition in axis/title text
    plt.xlabel("Neural function evaluations (NFE)")
    plt.ylabel(ylabel)
    plt.title(f"{title}\nNFE = neural function evaluations (sampling steps used by the method)")
    plt.legend(loc="best")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved: {out_path}")

def _choose_label_ticks(nfes, max_labels=10):
    # Pick a readable subset of NFE ticks to label (log-spaced), always keeping endpoints.
    nfes = sorted(set(int(v) for v in nfes if v and v > 0))
    if len(nfes) <= max_labels:
        return nfes
    logs = np.log10(nfes)
    targets = np.linspace(logs[0], logs[-1], num=max_labels)
    chosen = []
    for t in targets:
        i = int(np.argmin(np.abs(logs - t)))
        chosen.append(nfes[i])
    chosen = sorted(set(chosen))
    if nfes[0] not in chosen:
        chosen.insert(0, nfes[0])
    if nfes[-1] not in chosen:
        chosen.append(nfes[-1])
    return chosen

def combined_three_panel(gfid, glp, gtm, out_path, super_title):
    sns.set(style="whitegrid")
    # Vertical layout: 3 rows x 1 column
    fig, axes = plt.subplots(3, 1, figsize=(9, 12), sharex=False)
    ax_time, ax_lp, ax_fid = axes

    # Time (linear x-axis)
    for label in DISPLAY_ORDER:
        sub = gtm[gtm["label"] == label]
        if not sub.empty:
            ax_time.plot(sub["NFE"], sub["Time_sec_per_sample"], label=label, color=PALETTE[label], marker="o")
    ax_time.set_title("Time per sample (Seconds)")
    ax_time.set_ylabel("")  # remove vertical y-label
    ax_time.set_xlabel("Neural function evaluations (NFE)")

    # Collect all observed NFEs
    ticks_all = sorted(set(pd.concat([gfid["NFE"], glp["NFE"]]).astype(int).tolist()))
    # Label only a log-spaced subset for readability (keeps high NFEs legible)
    label_ticks = _choose_label_ticks(ticks_all, max_labels=10)

    def make_sparse_formatter(allowed_set):
        return FuncFormatter(lambda x, pos: f"{int(x)}" if int(round(x)) in allowed_set else "")

    # LPIPS (log-scale x-axis)
    for label in DISPLAY_ORDER:
        sub = glp[glp["label"] == label]
        if not sub.empty:
            ax_lp.plot(sub["NFE"], sub["LPIPS"], label=label, color=PALETTE[label], marker="o")
    ax_lp.set_title("LPIPS (lower is better)")
    ax_lp.set_xlabel("NFE (log scale)")
    ax_lp.set_ylabel("")
    ax_lp.set_xscale("log", base=10)
    if ticks_all:
        ax_lp.set_xticks(ticks_all)  # keep all tick marks
        ax_lp.xaxis.set_major_formatter(make_sparse_formatter(set(label_ticks)))  # label only a subset
        ax_lp.tick_params(axis="x", labelsize=9)

    # FID (log-scale x-axis)
    for label in DISPLAY_ORDER:
        sub = gfid[gfid["label"] == label]
        if not sub.empty:
            ax_fid.plot(sub["NFE"], sub["FID"], label=label, color=PALETTE[label], marker="o")
    ax_fid.set_title("FID (lower is better)")
    ax_fid.set_xlabel("NFE (log scale)")
    ax_fid.set_ylabel("")
    ax_fid.set_xscale("log", base=10)
    if ticks_all:
        ax_fid.set_xticks(ticks_all)  # keep all tick marks
        ax_fid.xaxis.set_major_formatter(make_sparse_formatter(set(label_ticks)))
        ax_fid.tick_params(axis="x", labelsize=9)

    # Tighter legend spacing above the first subplot
    handles, labels = ax_fid.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.985),
               borderaxespad=0.2, columnspacing=0.8, handletextpad=0.4, frameon=False)

    fig.suptitle(f"{super_title}\nNFE = neural function evaluations (sampling steps used by the method)",
                 y=1.01, fontsize=12)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")

def main():
    ap = argparse.ArgumentParser(description="Plot Time, LPIPS, FID vs NFE for EDM/CT/CD models on Bedroom-256.")
    ap.add_argument("--fid_csv", default="outputs/metrics/fid.csv")
    ap.add_argument("--lpips_csv", default="outputs/metrics/lpips.csv")
    ap.add_argument("--time_csv", default="outputs/metrics/time.csv")
    ap.add_argument("--task", default="inpainting")
    ap.add_argument("--out_dir", default="outputs/metrics")
    ap.add_argument("--prefix", default="bedroom256_all_models")
    args = ap.parse_args()

    gfid, glp, gtm = load_and_prepare(args.fid_csv, args.lpips_csv, args.time_csv, args.task)

    # Separate plots
    lineplot_metric(gtm, "Time_sec_per_sample", os.path.join(args.out_dir, f"{args.prefix}_time_vs_nfe.png"),
                    "Bedroom-256 (inpainting): Time vs NFE", "Time per sample (seconds)")
    lineplot_metric(glp, "LPIPS", os.path.join(args.out_dir, f"{args.prefix}_lpips_vs_nfe.png"),
                    "Bedroom-256 (inpainting): LPIPS vs NFE", "LPIPS (lower is better)")
    lineplot_metric(gfid, "FID", os.path.join(args.out_dir, f"{args.prefix}_fid_vs_nfe.png"),
                    "Bedroom-256 (inpainting): FID vs NFE", "FID (lower is better)")

    # Combined 3-panel (recommended for a clean, comparable view)
    combined_three_panel(
        gfid, glp, gtm,
        os.path.join(args.out_dir, f"{args.prefix}_all_metrics_vs_nfe.png"),
        "Bedroom-256 (inpainting): All metrics vs NFE"
    )

    print("Tip: The 3-panel combined figure provides the cleanest visual comparison without conflicting y-scales; keep the single-metric plots for detailed inspection.")

if __name__ == "__main__":
    main()
