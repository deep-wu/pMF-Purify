"""Prepare clean images, PGD views and the clean eligibility mask for adaptation."""

import argparse
import csv
from pathlib import Path

import torch
from torchvision.datasets import ImageFolder

from archs import LoRALinear
from attacks import attack
from configs import ARCHES, STRENGTHS, TRAIN
from dataset import load_rgb
from purifier import Generator, classifier, configure


def training_rows(root, manifest):
    """Use explicit sample IDs when available, or draw a new seeded training split."""
    root = root.resolve()
    n = TRAIN["fit"] + TRAIN["held"]
    if manifest is None:
        index = ImageFolder(root)
        if len(index.classes) != 1000 or len(index) < n or root.name.lower() in {"val","validation"}:
            raise ValueError("Supply the ImageNet training folder or a training CSV")
        rng = torch.Generator().manual_seed(TRAIN["seed"])
        indices = torch.randperm(len(index), generator=rng)[:n].tolist()
        rows = [
            (
                i,
                Path(index.samples[i][0]),
                index.samples[i][1],
                "fit" if j < TRAIN["fit"] else "held",
            )
            for j, i in enumerate(indices)
        ]
    else:
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            rows = [
                (
                    int(r["sample_id"]),
                    (root / r["relative_path"]).resolve(),
                    int(r["label"]),
                    r["split"],
                )
                for r in csv.DictReader(f)
            ]
    if len(rows) != n or len({r[0] for r in rows}) != n or len({r[1] for r in rows}) != n:
        raise ValueError(f"Expected {n} unique training images and sample IDs")
    for part in ("fit", "held"):
        if sum(r[3] == part for r in rows) != TRAIN[part]:
            raise ValueError(f"Incorrect size for {part}")
    for i, path, y, _ in rows:
        if i < 0 or not 0 <= y < 1000 or not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid training sample {i}")
    return rows


def build_bank(rows, gen, models, source, device):
    n = len(rows)
    gen.load_adapters(source["source_lora"])
    # Compute the eligibility mask with the pretrained pMF backbone.
    adapters = [m for m in gen.modules() if isinstance(m, LoRALinear)]
    bank = dict(
        source_lora=source["source_lora"],
        strengths=STRENGTHS,
        ids=torch.tensor([r[0] for r in rows]),
        labels=torch.tensor([r[2] for r in rows]),
        mask=torch.empty(n, len(ARCHES), dtype=torch.bool),
        clean=torch.empty(n, 3, 224, 224),
    )
    for k in ("router", "selector_recipe"):
        if k in source:
            bank[k] = source[k]
    for part in ("fit", "held"):
        bank[part] = torch.tensor(
            [j for j, r in enumerate(rows) if r[3] == part], dtype=torch.long
        )
    for arch in ARCHES:
        for v in ("pgd100", "targetpgd40"):
            bank[f"{arch}_{v}"] = torch.empty_like(bank["clean"])
    strength = torch.tensor([TRAIN["base_strength"]], device=device)
    for j, (i, path, y, _) in enumerate(rows):
        x = load_rgb(path).unsqueeze(0).to(device)
        bank["clean"][j] = x[0].cpu()
        label = torch.tensor([y], device=device)
        with torch.no_grad():
            for layer in adapters:
                layer.enabled = False
            try:
                base = gen(x, bank["ids"][j : j + 1], strength)
            finally:
                for layer in adapters:
                    layer.enabled = True
        for col, arch in enumerate(ARCHES):
            model = models[arch]
            with torch.no_grad():
                bank["mask"][j, col] = model(base).argmax(1).item() == y
            for v in ("pgd100", "targetpgd40"):
                bank[f"{arch}_{v}"][j] = attack(model, x, label, i, arch, v)[0].cpu()
        if (j + 1) % 25 == 0:
            print("Prepared", j + 1, "of", n, flush=True)
    return bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="ImageNet training root")
    parser.add_argument(
        "--manifest", type=Path, help="CSV with sample_id,relative_path,label,split"
    )
    parser.add_argument("--source", type=Path, required=True, help="Source adapter checkpoint")
    parser.add_argument("--pmf", type=Path, required=True)
    parser.add_argument("--classifier-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("data/train.pt"))
    args = parser.parse_args()
    csv_path = args.output.with_suffix(".csv")
    if args.output.exists() or csv_path.exists() or args.output == csv_path:
        parser.error("Choose a new bank filename and CSV path")
    configure()
    device = torch.device(args.device)
    rows = training_rows(args.train, args.manifest)
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if "source_lora" not in source:
        parser.error("Expected a source_lora state dictionary")
    if tuple(source.get("strengths", STRENGTHS)) != STRENGTHS:
        parser.error("Unexpected source strength grid")
    gen = Generator(args.pmf).to(device).eval()
    models = {a: classifier(a, args.classifier_dir).to(device) for a in ARCHES}
    bank = build_bank(rows, gen, models, source, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        torch.save(bank, f)
    with csv_path.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "relative_path", "label", "split"])
        writer.writerows(
            (i, p.relative_to(args.train.resolve()).as_posix(), y, split)
            for i, p, y, split in rows
        )
    print("Saved", args.output, csv_path)


if __name__ == "__main__":
    main()
