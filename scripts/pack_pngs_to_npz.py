import argparse
import glob
import os
from PIL import Image
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", required=True)
    parser.add_argument("--out_npz", required=True)
    parser.add_argument("--image_size", type=int, default=0, help="optional resize (square)")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.in_dir, "*.png")))
    if not paths:
        raise ValueError(f"no PNGs found in {args.in_dir}")
    imgs = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        if args.image_size > 0:
            img = img.resize((args.image_size, args.image_size), Image.BICUBIC)
        imgs.append(np.array(img, dtype=np.uint8))
    arr = np.stack(imgs, axis=0)
    os.makedirs(os.path.dirname(args.out_npz) or ".", exist_ok=True)
    np.savez(args.out_npz, arr_0=arr)
    print(f"wrote {args.out_npz} with shape {arr.shape}")


if __name__ == "__main__":
    main()