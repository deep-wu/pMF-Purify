"""ImageNet preprocessing and validation subset."""

import csv
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.datasets import ImageFolder
from torchvision.transforms import functional as TF

from configs import HERE


def read_ids(path):
    with Path(path).open(encoding="utf8", newline="") as f:
        pairs = [(int(r["sample_id"]), int(r["label"])) for r in csv.DictReader(f)]
    if (
        any(i < 0 or i >= 50000 for i, _ in pairs)
        or len(dict(pairs)) != 1000
        or sorted(y for i, y in pairs) != list(range(1000))
    ):
        raise ValueError("Expected exactly 1,000 distinct IDs and one image per class")
    return pairs


def validation_ids(manifest=None):
    ids = read_ids(HERE / "val1000.csv")
    if manifest is None:
        return ids, None
    rows = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))["rows"]
    if [(r["sample_id"], r["label"]) for r in rows] != ids:
        raise ValueError("Manifest differs from Table I")
    return ids, rows


def load_rgb(path):
    with Image.open(path) as image:
        return TF.to_tensor(TF.resize(image.convert("RGB"), [224, 224], antialias=True))


def images(root, ids, rows):
    root = Path(root)
    if rows is None:
        index = ImageFolder(root)
        if len(index.classes) != 1000 or len(index) != 50000:
            raise ValueError("Use all 50,000 images in sorted WNID folders or pass --manifest")
    for offset, (i, y) in enumerate(ids):
        if rows is not None:
            row = rows[offset]
            path = (root / row["relative_path"]).resolve()
            if (
                not path.is_relative_to(root.resolve())
                or hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]
            ):
                raise ValueError(f"Validation hash mismatch for ID {i}")
        else:
            path, label = index.samples[i]
            if label != y:
                raise ValueError(f"Label mismatch for ID {i}")
        yield load_rgb(path).unsqueeze(0), i, y
