"""Verify the test images of each identity with the saved PLAID models.

Pass one run directory per seed; metrics are averaged over identities within a
run, then reported as mean +- std over runs.

Example:
    python test.py --runs runs/CEDAR_resnet18/seed*
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from tqdm import tqdm

from plaid import PLAID, Identity, aggregate, evaluate, load_images

METRICS = ("auroc", "f1_max", "acc_max")


def test_run(run_dir, aggregation, model=None):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if model is None or model.backbone_name != cfg["backbone"]:
        model = PLAID(cfg["backbone"])
    rows = []
    for name in tqdm(cfg["identities"], desc=os.path.basename(run_dir.rstrip("/"))):
        model.load_state_dict(torch.load(os.path.join(run_dir, f"{name}.pt"), weights_only=False))
        paths, labels = Identity(cfg["data_root"], name).test_set()
        maps = model.score_maps(load_images(paths, cfg["img_size"]))
        res = evaluate(labels, aggregate(maps, aggregation))
        rows.append({"identity": name, **res})

    with open(os.path.join(run_dir, f"results_{aggregation}.csv"), "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {m: float(np.mean([r[m] for r in rows])) for m in METRICS}
    print(run_dir, " ".join(f"{m}={summary[m] * 100:.2f}" for m in METRICS))
    return summary, model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="run directories written by train.py")
    p.add_argument("--aggregation", default="mean", choices=["mean", "max", "topk", "voting"])
    args = p.parse_args()

    model, summaries = None, []
    for run in args.runs:
        summary, model = test_run(run, args.aggregation, model)
        summaries.append(summary)

    print(f"\n{len(summaries)} run(s):")
    for m in METRICS:
        v = np.array([s[m] for s in summaries]) * 100
        print(f"  {m:8s} {v.mean():.2f} +- {v.std():.2f}")


if __name__ == "__main__":
    main()
