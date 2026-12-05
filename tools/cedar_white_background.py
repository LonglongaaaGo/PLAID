"""Set the background of every CEDAR image to white.

In the original CEDAR release, genuine and forged signatures are stored in different
image formats with different background intensities. We remove this difference before
building the dataset, so that the classes cannot be separated by the background alone.

The signature is segmented with Otsu's threshold, and all other pixels are set to white.

Example:
    python tools/cedar_white_background.py --in_root /path/to/CEDAR/signatures \
        --out_root /path/to/CEDAR_white
    python tools/build_dataset.py --split splits/CEDAR.txt \
        --raw_root /path/to/CEDAR_white --out_root data/CEDAR
"""
import argparse
import os

import cv2
import numpy as np


def white_background(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    white = np.ones_like(img) * 255
    fg = cv2.bitwise_and(img, img, mask=mask)
    bg = cv2.bitwise_and(white, white, mask=cv2.bitwise_not(mask))
    return cv2.add(fg, bg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_root", required=True)
    p.add_argument("--out_root", required=True)
    args = p.parse_args()

    n = 0
    for root, _, files in os.walk(args.in_root):
        for f in files:
            if f.startswith(".") or not f.lower().endswith(".png"):
                continue
            dst = os.path.join(args.out_root, os.path.relpath(root, args.in_root), f)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            cv2.imwrite(dst, white_background(cv2.imread(os.path.join(root, f))))
            n += 1
    print(f"processed {n} images -> {args.out_root}")


if __name__ == "__main__":
    main()
