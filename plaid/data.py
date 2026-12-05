"""Dataset layout, identity split and support sampling.

Expected layout (one folder per identity)::

    <root>/<identity>/train/good/*   genuine support pool
    <root>/<identity>/train/forge/*  forgery support pool
    <root>/<identity>/test/good/*    genuine test images
    <root>/<identity>/test/forge/*   forgery test images

The last 20% of identities (natural sort order) are the test identities;
the other 80% are only used by trainable baselines, never by PLAID.
"""
import os
import re

import torch
from PIL import Image, ImageFile
from torchvision import transforms

# A few LivDet 2015 Green Bit images are truncated; load them as the original experiments did.
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".bmp")


def natural_key(name):
    m = re.match(r"^(.*?)(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, -1)


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(IMG_EXTS) and not f.startswith("."))


def test_identities(root, test_ratio=0.2):
    ids = sorted((d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)) and not d.startswith(".")),
                 key=natural_key)
    return ids[-int(len(ids) * test_ratio):]


class Identity:
    def __init__(self, root, name):
        self.name = name
        base = os.path.join(root, name)
        self.support = {c: list_images(os.path.join(base, "train", c)) for c in ("good", "forge")}
        self.test = {c: list_images(os.path.join(base, "test", c)) for c in ("good", "forge")}

    def sample_support(self, k, rng):
        """Draw up to k genuine and k forgery support images (all if fewer)."""
        out = {}
        for c, paths in self.support.items():
            paths = list(paths)
            rng.shuffle(paths)
            out[c] = paths[:k]
        return out["good"], out["forge"]

    def test_set(self):
        """Test image paths and labels (1 = forgery, 0 = genuine)."""
        paths = self.test["forge"] + self.test["good"]
        labels = [1] * len(self.test["forge"]) + [0] * len(self.test["good"])
        return paths, labels


_TRANSFORMS = {}


def load_images(paths, size=224):
    if size not in _TRANSFORMS:
        _TRANSFORMS[size] = transforms.Compose([
            transforms.Resize((size, size), Image.Resampling.LANCZOS),
            transforms.ToTensor(),  # no mean/std normalisation, as in the paper experiments
        ])
    tf = _TRANSFORMS[size]
    return torch.stack([tf(Image.open(p).convert("RGB")) for p in paths])
