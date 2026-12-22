"""Evaluate pMF-Purify on the fixed ImageNet validation IDs of Table I."""

import argparse
import csv
from pathlib import Path
import torch
from attacks import attack
from dataset import images, validation_ids
from purifier import Generator, classifier, configure, load_pipeline
from configs import ARCHES, STRENGTHS, VIEWS, ATTACKS

FIELDS = ("architecture", "view", "sample_id", "label", "strength", "prediction")


def summarize(rows, ids, arches=ARCHES):
    truth = dict(ids)
    groups = {(a, v): {} for a in arches for v in VIEWS}
    for r in rows:
        group = groups[r["architecture"], r["view"]]
        i, y, k = map(int, (r["sample_id"], r["label"], r["prediction"]))
        if (
            i in group
            or truth.get(i) != y
            or not 0 <= k < 1000
            or float(r["strength"]) not in STRENGTHS
        ):
            raise ValueError(f"Invalid or duplicate prediction: {r}")
        group[i] = int(y == k)
    if not truth or any(g.keys() != truth.keys() for g in groups.values()):
        raise ValueError("Incomplete predictions")
    result = {}
    for a in arches:
        acc = [sum(groups[a, v].values()) * 100 / len(truth) for v in VIEWS]
        result[a] = acc + [sum(acc[1:]) / 3]
    return result


def display(result):
    print("Backbone      Clean   PGD-100  AutoAttack   Target-PGD-40    Mean3")
    for name, (c, p, a, t, m) in result.items():
        print(f"{name:<12} {c:6.2f} {p:9.2f} {a:11.2f} {t:15.2f} {m:8.2f}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--val", type=Path, required=True, help="ImageNet validation folder by WNID"
    )
    parser.add_argument(
        "--manifest", type=Path, help="original manifest.json for exact file/hash checks"
    )
    parser.add_argument("--pmf", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="pMF-Purify checkpoint")
    parser.add_argument("--classifier-dir", type=Path, help="local torchvision V1 checkpoints")
    parser.add_argument("--arch", choices=(*ARCHES, "both"), default="both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--limit", type=int, default=1000, help="first N examples for debugging")
    parser.add_argument("--output", type=Path, default=Path("results/predictions.csv"))
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000:
        parser.error("limit must be in [1,1000]")
    return args


def evaluate(args):
    configure()
    device = torch.device(args.device)
    ids, manifest = validation_ids(args.manifest)
    arches = ARCHES if args.arch == "both" else (args.arch,)
    if args.limit < 1000:
        print("Subset check only:", args.limit, "images")
    if args.val and not args.manifest:
        print("Using original ImageFolder ordinals. Supply --manifest to verify file hashes.")
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    generator = Generator(args.pmf, amp=not args.fp32)
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for arch in arches:
            model = classifier(arch, args.classifier_dir).to(device)
            pipeline = load_pipeline(generator, weights, arch).to(device)
            for count, (clean, i, y) in enumerate(
                images(args.val, ids[: args.limit], manifest), start=1
            ):
                clean = clean.to(device)
                label = torch.tensor([y], device=device)
                for view in VIEWS:
                    rgb = attack(model, clean, label, i, arch, view)
                    budget = 0 if view == "clean" else ATTACKS[view]["eps_255"]
                    if (
                        not torch.isfinite(rgb).all()
                        or rgb.min() < 0
                        or rgb.max() > 1
                        or (rgb - clean).abs().max() * 255 > budget + 0.001
                    ):
                        raise ValueError(f"Invalid {view} image at ID {i}")
                    with torch.no_grad():
                        logits, _, s, _ = pipeline(model, rgb, torch.tensor([i]), arch)
                    row = dict(
                        architecture=arch,
                        view=view,
                        sample_id=i,
                        label=y,
                        strength=round(s.item(), 2),
                        prediction=logits.argmax(1).item(),
                    )
                    rows.append(row)
                    writer.writerow(row)
                if count % 25 == 0:
                    print(arch, count, flush=True)
            del model, pipeline
    display(summarize(rows, ids[: args.limit], arches))


if __name__ == "__main__":
    evaluate(parse_args())
