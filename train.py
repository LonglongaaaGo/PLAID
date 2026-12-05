"""Model each test identity from its k-shot support set and save the hyperplanes.

PLAID is training-free: "training" fits the per-patch Gaussians and LDA
hyperplanes of every identity from k genuine and k forgery support images.

Example:
    python train.py --data_root data/CEDAR --backbone resnet18 --shot 8 --seed 111 \
        --out_dir runs/CEDAR_resnet18/seed111
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from plaid import PLAID, Identity, load_images, test_identities


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--backbone", default="resnet18")
    p.add_argument("--shot", type=int, default=8, help="k genuine and k forgery support images")
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--test_ratio", type=float, default=0.2)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    model = PLAID(args.backbone)
    names = test_identities(args.data_root, args.test_ratio)
    times = []
    for name in tqdm(names, desc="modeling"):
        ident = Identity(args.data_root, name)
        genuine, forgery = ident.sample_support(args.shot, rng)
        g, f = load_images(genuine, args.img_size), load_images(forgery, args.img_size)
        t0 = time.time()
        model.fit(g, f)
        times.append(time.time() - t0)
        state = model.state_dict()
        state.update(support_genuine=genuine, support_forgery=forgery)
        torch.save(state, os.path.join(args.out_dir, f"{name}.pt"))

    with open(os.path.join(args.out_dir, "config.json"), "w") as fp:
        json.dump({**vars(args), "identities": names}, fp, indent=2)
    print(f"Modeled {len(names)} identities, {np.mean(times):.2f}s per identity -> {args.out_dir}")


if __name__ == "__main__":
    main()
