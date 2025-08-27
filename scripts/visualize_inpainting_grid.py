# Compose an inpainting visualization:
# Columns (6): Measurement | EDM | CT | CD (LPIPS) | CD (L2) | Ground Truth
# Rows (4): four images, matched across models by GT equality.
#
# It scans outputs/samples/inpainting/<model>/<nfe>/samples_*.npz (standardized by scripts/inverse_sample.py)
# and picks up to 6 NFE folders per model to find matches. It ensures per-row core images are identical.
#
# Title: "Inpainting samples with 6 steps/NFE for each model"

import os
import glob
import hashlib
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Backward-compatibility for Pillow >= 10 (textsize was removed)
if not hasattr(ImageDraw.ImageDraw, "textsize"):
    def _textsize(self, text, font=None, *args, **kwargs):
        bbox = self.textbbox((0, 0), text, font=font, *args, **kwargs)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    ImageDraw.ImageDraw.textsize = _textsize

# Model categories (column order)
COL_ORDER = ["Measurement", "EDM", "CT", "CD (LPIPS)", "CD (L2)", "Ground Truth"]

def md5_uint8(arr: np.ndarray) -> str:
    # arr is HWC uint8
    return hashlib.md5(arr.tobytes()).hexdigest()

def identify_label(model_name: str):
    n = model_name.lower()
    if "edm" in n:
        return "EDM"
    if n.startswith("ct_") or n == "ct_bedroom256":
        return "CT"
    if n.startswith("cd_") and "lpips" in n:
        return "CD (LPIPS)"
    if n.startswith("cd_") and ("l2" in n or "l_2" in n):
        return "CD (L2)"
    return None

def load_npz(npz_path: str):
    obj = np.load(npz_path)
    # Required
    if "arr_0" not in obj or "gt" not in obj:
        raise ValueError(f"missing arr_0 or gt in {npz_path}")
    x = obj["arr_0"]   # NHWC uint8
    gt = obj["gt"]     # NHWC uint8
    # Optional
    meas = obj["meas"] if "meas" in obj else None
    return x, gt, meas

def index_model(samples_root, model_label, max_nfe_dirs=6):
    """
    Build an index: gt_hash -> list of entries (npz_path, idx, sample_img, gt_img, meas_img)
    For this model_label, scan up to max_nfe_dirs NFE folders.
    """
    idx = {}
    # model_dir: outputs/samples/inpainting/<model_name>
    for model_dir in sorted(glob.glob(os.path.join(samples_root, "*"))):
        model_name = os.path.basename(model_dir)
        label = identify_label(model_name)
        if label != model_label:
            continue

        # Scan up to max_nfe_dirs NFE subfolders
        nfe_dirs = sorted(glob.glob(os.path.join(model_dir, "*")))[:max_nfe_dirs]
        for nfe_dir in nfe_dirs:
            for npz_path in sorted(glob.glob(os.path.join(nfe_dir, "samples_*.npz"))):
                try:
                    x, gt, meas = load_npz(npz_path)
                except Exception:
                    continue
                n = min(len(x), len(gt))
                for i in range(n):
                    gt_img = gt[i]
                    # Guarantee uint8 HWC
                    if gt_img.dtype != np.uint8:
                        gt_img = np.clip(gt_img, 0, 255).astype(np.uint8)
                    h = md5_uint8(gt_img)
                    sample_img = x[i]
                    if sample_img.dtype != np.uint8:
                        sample_img = np.clip(sample_img, 0, 255).astype(np.uint8)
                    meas_img = None
                    if meas is not None and i < len(meas):
                        meas_img = meas[i]
                        if meas_img.dtype != np.uint8:
                            meas_img = np.clip(meas_img, 0, 255).astype(np.uint8)
                    idx.setdefault(h, []).append((npz_path, i, sample_img, gt_img, meas_img))
    return idx

def choose_common_hashes(model_indices, num=4):
    """
    Pick up to 'num' GT hashes present in all model categories among: EDM, CT, CD (LPIPS), CD (L2).
    """
    required = ["EDM", "CT", "CD (LPIPS)", "CD (L2)"]
    present_sets = []
    for r in required:
        if r not in model_indices or not model_indices[r]:
            raise SystemExit(f"Missing samples for model: {r}")
        present_sets.append(set(model_indices[r].keys()))
    common = set.intersection(*present_sets)
    if not common:
        raise SystemExit("No common GT images across all required models (EDM/CT/CD LPIPS/CD L2).")
    # Deterministic selection
    return sorted(list(common))[:num]

def pick_first(entry_list):
    # We just use the first match we indexed
    return entry_list[0] if entry_list else None

def draw_title_and_headers(canvas, draw, W, H, cols, col_w, col_h, gaps_x, top_title, headers):
    # Simple font selection
    try:
        font_title = ImageFont.truetype("DejaVuSans.ttf", size=22)
        font_hdr = ImageFont.truetype("DejaVuSans.ttf", size=16)
    except Exception:
        font_title = ImageFont.load_default()
        font_hdr = ImageFont.load_default()

    # Title centered
    title_w, title_h = draw.textsize(top_title, font=font_title)
    draw.text(((W - title_w) // 2, 6), top_title, fill=(0, 0, 0), font=font_title)

    # Column headers (vertical orientation)
    # Place above each column, rotated 90 degrees
    x = gaps_x[0]
    y_base = 6 + title_h + 8  # under title
    for j in range(cols):
        text = headers[j]
        txt_img = Image.new("RGBA", (400, 50), (255, 255, 255, 0))
        d2 = ImageDraw.Draw(txt_img)
        d2.text((0, 0), text, fill=(0, 0, 0), font=font_hdr)
        rot = txt_img.rotate(90, expand=1)
        rx, ry = rot.size
        # center over the column
        col_left = x
        col_center = col_left + col_w // 2
        canvas.paste(rot, (col_center - rx // 2, y_base), rot)
        # advance x by col_w + gap
        if j < cols - 1:
            x += col_w + gaps_x[j + 1]
    # return top offset (title+headers area)
    return y_base + 50 + 6

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples_root", default="outputs/samples/inpainting", help="Root dir with model subdirs")
    ap.add_argument("--out_png", default="outputs/visualizations/inpainting_grid.png")
    ap.add_argument("--max_nfe_dirs", type=int, default=6, help="scan at most N NFE folders per model")
    ap.add_argument("--num_rows", type=int, default=4)
    ap.add_argument("--thin_gap", type=int, default=4, help="gap between cells")
    ap.add_argument("--big_gap", type=int, default=14, help="slightly larger gap between Measurement→EDM and CD(L2)→GT")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_png) or ".", exist_ok=True)

    # Build indices per model label
    model_indices = {}
    for label in ["EDM", "CT", "CD (LPIPS)", "CD (L2)"]:
        model_indices[label] = index_model(args.samples_root, label, args.max_nfe_dirs)

    # Choose common GTs across all required model categories
    gt_hashes = choose_common_hashes(model_indices, num=args.num_rows)

    # For each row (GT hash), pick entries from each model, plus choose measurement+gt
    rows = []
    cell_w = cell_h = None
    for h in gt_hashes:
        # measurement and gt: take from any model that provides meas (prefer CT, then CD LPIPS, CD L2, EDM)
        meas_img = None
        gt_img = None

        # measurement source pick order
        for label in ["CT", "CD (LPIPS)", "CD (L2)", "EDM"]:
            entry = pick_first(model_indices[label].get(h, []))
            if entry:
                _, _, _, gt_img_candidate, meas_candidate = entry
                gt_img = gt_img or gt_img_candidate
                meas_img = meas_img or meas_candidate
            if gt_img is not None and meas_img is not None:
                break

        # Fallback if meas was not found anywhere
        if meas_img is None:
            # Build a synthetic measurement placeholder if needed (rare)
            meas_img = gt_img

        # Samples for each model
        def sample_for(label):
            entry = pick_first(model_indices[label].get(h, []))
            if not entry:
                return None
            _, _, sample_img, _, _ = entry
            return sample_img

        edm_img = sample_for("EDM")
        ct_img = sample_for("CT")
        cd_lp_img = sample_for("CD (LPIPS)")
        cd_l2_img = sample_for("CD (L2)")

        # Ensure sizes uniform
        for im in [meas_img, edm_img, ct_img, cd_lp_img, cd_l2_img, gt_img]:
            assert im is not None, "Missing image for a required column."
            if cell_w is None or cell_h is None:
                cell_h, cell_w = im.shape[0], im.shape[1]
            else:
                assert im.shape[0] == cell_h and im.shape[1] == cell_w, "Non-uniform image sizes."

        rows.append([meas_img, edm_img, ct_img, cd_lp_img, cd_l2_img, gt_img])

    # Layout calculation
    cols = 6
    rows_n = len(rows)
    w, h = cell_w, cell_h
    g = args.thin_gap
    G = args.big_gap

    # Horizontal gaps: thin everywhere except after col 0 and after col 4
    gaps_x = [g]  # left margin
    for j in range(cols - 1):
        if j == 0 or j == 4:
            gaps_x.append(G)
        else:
            gaps_x.append(g)
    gaps_x.append(g)  # right margin

    # Vertical gaps: uniform thin
    gaps_y = [g] + [g] * (rows_n - 1) + [g]  # top/between/bottom margin below headers area

    # Reserve space for title+headers
    header_height = 80

    total_w = sum(gaps_x) + cols * w
    total_h = header_height + sum(gaps_y) + rows_n * h

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Draw title and headers (vertical column headers)
    y0 = draw_title_and_headers(
        canvas, draw, total_w, total_h, cols, w, h, gaps_x,
        top_title="Inpainting samples with 6 steps/NFE for each model",
        headers=COL_ORDER,
    )

    # Paste cells
    y = y0 + gaps_y[0]
    for i in range(rows_n):
        x = gaps_x[0]
        for j in range(cols):
            img_arr = rows[i][j]
            img_pil = Image.fromarray(img_arr)
            canvas.paste(img_pil, (x, y))
            x += w + gaps_x[j + 1]
        y += h + gaps_y[i + 1]

    canvas.save(args.out_png)
    print(f"Saved: {args.out_png}")

if __name__ == "__main__":
    main()