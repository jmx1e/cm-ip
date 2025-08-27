# # Extract from a specific npz file
# python scripts/npz_to_pngs.py outputs/samples/bedroom256/inpainting/ct_bedroom256/inpainting_samples_64x256x256x3.npz

# # Extract using glob pattern
# python scripts/npz_to_pngs.py "outputs/samples/bedroom256/inpainting/ct_bedroom256/*_samples_*.npz"

# # Specify custom output directory and limit images
# python scripts/npz_to_pngs.py outputs/samples/bedroom256/inpainting/ct_bedroom256/inpainting_samples_64x256x256x3.npz --out_dir my_images --max_images 50

# # Custom prefix for filenames
# python scripts/npz_to_pngs.py outputs/samples/bedroom256/inpainting/ct_bedroom256/inpainting_samples_64x256x256x3.npz --prefix bedroom_inpaint

import argparse
import os
import glob
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Extract images from .npz sample files to PNG format")
    parser.add_argument("npz_path", help="Path to .npz file containing samples")
    parser.add_argument("--out_dir", help="Output directory for PNG files (default: same dir as npz with _images suffix)")
    parser.add_argument("--prefix", default="sample", help="Prefix for output image filenames")
    parser.add_argument("--max_images", type=int, default=None, help="Maximum number of images to extract")
    args = parser.parse_args()

    # Handle glob patterns in npz_path
    if "*" in args.npz_path:
        npz_files = sorted(glob.glob(args.npz_path))
        if not npz_files:
            raise ValueError(f"No .npz files found matching pattern: {args.npz_path}")
        npz_path = npz_files[0]  # Use first match
        print(f"Found {len(npz_files)} files, using: {npz_path}")
    else:
        npz_path = args.npz_path

    if not os.path.exists(npz_path):
        raise ValueError(f"NPZ file not found: {npz_path}")

    # Determine output directory
    if args.out_dir:
        out_dir = args.out_dir
    else:
        npz_dir = os.path.dirname(npz_path)
        npz_name = os.path.splitext(os.path.basename(npz_path))[0]
        out_dir = os.path.join(npz_dir, f"{npz_name}_images")

    os.makedirs(out_dir, exist_ok=True)

    # Load the npz file
    print(f"Loading {npz_path}...")
    data = np.load(npz_path)
    print(f"NPZ keys: {list(data.files)}")
    # Find the samples array (could be 'arr_0', first unnamed array, etc.)
    if 'arr_0' in data:
        samples = data['arr_0']
    elif len(data.files) > 0:
        # Use first array if no 'arr_0'
        samples = data[data.files[0]]
    else:
        raise ValueError("No arrays found in npz file")

    print(f"Found samples with shape: {samples.shape}")
    
    # Limit number of images if specified
    num_images = len(samples)
    if args.max_images is not None:
        num_images = min(num_images, args.max_images)

    # Extract and save images
    print(f"Extracting {num_images} images to {out_dir}...")
    for i in range(num_images):
        img_array = samples[i]
        
        # Convert to PIL Image
        # Ensure uint8 format
        if img_array.dtype != np.uint8:
            # Assume values are in [0, 255] range
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        
        img = Image.fromarray(img_array)
        
        # Save as PNG
        filename = f"{args.prefix}_{i:06d}.png"
        filepath = os.path.join(out_dir, filename)
        img.save(filepath)
        
        if (i + 1) % 100 == 0:
            print(f"Saved {i + 1}/{num_images} images...")

    print(f"Extraction complete! Images saved to: {out_dir}")
    print(f"Total images: {num_images}")

    # Also extract ground truth if available (for inverse tasks)
    if 'gt' in data:
        gt_samples = data['gt']
        gt_dir = os.path.join(out_dir, "ground_truth")
        os.makedirs(gt_dir, exist_ok=True)
        
        print(f"Also extracting {min(len(gt_samples), num_images)} ground truth images...")
        for i in range(min(len(gt_samples), num_images)):
            gt_array = gt_samples[i]
            
            if gt_array.dtype != np.uint8:
                gt_array = np.clip(gt_array, 0, 255).astype(np.uint8)
            
            gt_img = Image.fromarray(gt_array)
            gt_filename = f"gt_{i:06d}.png"
            gt_filepath = os.path.join(gt_dir, gt_filename)
            gt_img.save(gt_filepath)
        
        print(f"Ground truth images saved to: {gt_dir}")

    # Also extract measurements if available
    if 'meas' in data:
        meas_samples = data['meas']
        meas_dir = os.path.join(out_dir, "measurement")
        os.makedirs(meas_dir, exist_ok=True)

        print(f"Also extracting {min(len(meas_samples), num_images)} measurements...")
        for i in range(min(len(meas_samples), num_images)):
            meas_array = meas_samples[i]
            if meas_array.dtype != np.uint8:
                meas_array = np.clip(meas_array, 0, 255).astype(np.uint8)
            meas_img = Image.fromarray(meas_array)
            meas_filename = f"meas_{i:06d}.png"
            meas_filepath = os.path.join(meas_dir, meas_filename)
            meas_img.save(meas_filepath)

        print(f"Measurement images saved to: {meas_dir}")


if __name__ == "__main__":
    main()