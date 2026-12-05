"""Build the PLAID folder layout from an original dataset download and a split file.

Each line of a split file is a target path ``<identity>/<train|test>/<good|forge>/<file name>``.
The file is looked up by name under ``--raw_root`` (searched recursively) and
copied to ``--out_root``.

Example:
    python tools/build_dataset.py --split splits/GPDS-150.txt \
        --raw_root /path/to/GPDS --out_root data/GPDS-150
"""
import argparse
import os
import shutil
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plaid.data import natural_key  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--raw_root", required=True)
    p.add_argument("--out_root", required=True)
    p.add_argument("--test_ratio", type=float, default=0.2)
    args = p.parse_args()

    index = defaultdict(list)
    for root, _, files in os.walk(args.raw_root):
        for f in files:
            if not f.startswith("."):
                index[f].append(os.path.join(root, f))

    targets = [l.strip() for l in open(args.split) if l.strip()]
    problems = []
    for rel in targets:
        name = os.path.basename(rel)
        # GPDS-150 file names carry a " (Copy)" suffix in our split
        found = index.get(name) or index.get(name.replace(" (Copy)", ""), [])
        if len(found) != 1:
            problems.append((rel, "missing" if not found else "ambiguous"))
            continue
        dst = os.path.join(args.out_root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(found[0], dst)

    print(f"copied {len(targets) - len(problems)}/{len(targets)} images to {args.out_root}")
    if not problems:
        return
    # Images of training identities are only used by learning-based baselines, not by PLAID.
    ids = sorted({t.split("/")[0] for t in targets}, key=natural_key)
    test_ids = set(ids[-int(len(ids) * args.test_ratio):])
    in_test = [(rel, why) for rel, why in problems if rel.split("/")[0] in test_ids]
    train_ids = sorted({rel.split("/")[0] for rel, _ in problems} - test_ids, key=natural_key)
    if train_ids:
        print(f"warning: {len(problems) - len(in_test)} images of training identities {train_ids} "
              "could not be matched (not used by PLAID)")
    if in_test:
        for rel, why in in_test[:10]:
            print(f"  {why}: {rel}")
        raise SystemExit(f"{len(in_test)} images of test identities could not be matched")


if __name__ == "__main__":
    main()
