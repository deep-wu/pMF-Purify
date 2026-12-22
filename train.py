"""Train the selector, adapt pMF and repair features, then calibrate the selector."""

import argparse
import math
from itertools import combinations
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from configs import CONFIG, TRAIN, ARCHES, STRENGTHS
from archs import (
    Router,
    Repair,
    capture,
    classify_feature,
    descriptor,
    feature_loss,
    state,
)
from purifier import Generator, Purifier, classifier, configure

JOINT = CONFIG["joint"]
REFINE = CONFIG["refinement"]
CAL = CONFIG["calibration"]
NATIVE = TRAIN["attack_by_backbone"]
VIEWS = ("clean", "targetpgd40", "pgd100")


def indices_for_step(count, batch, seed, step):
    steps = (count + batch - 1) // batch
    epoch, position = divmod(step, steps)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed + epoch * 31337))
    return order[position * batch : (position + 1) * batch]


def pixels(bank, arch, view, idx, device):
    key = "clean" if view == "clean" else f"{arch}_{view}"
    return bank[key][idx].to(device)


@torch.no_grad()
def candidates(gen, model, arch, rgb, ids, repair=None):
    """Shared per-ID noise across all K actions, evaluated offline."""
    logits, raw = capture(model, rgb)
    predictions = []
    for s in STRENGTHS:
        strength = rgb.new_full((len(ids),), s)
        image = gen(rgb, ids, strength)
        output, pur = capture(model, image)
        if repair is not None:
            output = classify_feature(model, repair(pur, raw, strength))
        predictions.append(output.argmax(1))
    return descriptor(rgb, logits, arch), torch.stack(predictions, 1)


def fit_selector(x, predictions, labels, recipe):
    # One training input may have several correct strengths.
    y = predictions.eq(labels[:, None]).float()
    router = Router(x.mean(0), x.std(0, unbiased=False))
    opt = torch.optim.AdamW(
        router.parameters(), lr=recipe["lr"], weight_decay=TRAIN["weight_decay"]
    )
    rng = torch.Generator().manual_seed(recipe["seed"])
    for _ in range(recipe["epochs"]):
        for i in torch.randperm(len(y), generator=rng).split(recipe["batch_size"]):
            loss = F.binary_cross_entropy_with_logits(router(x[i]), y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return router.eval().requires_grad_(False)


def selector(bank, gen, models, device):
    if "router" in bank:
        net = Router(torch.zeros(18), torch.ones(18))
        net.load_state_dict(bank["router"])
        return net
    blocks = []
    for arch in ARCHES:
        for v in ("clean", NATIVE[arch]):
            for ix in bank["fit"].split(8):
                x, p = candidates(
                    gen, models[arch], arch, pixels(bank, arch, v, ix, device), bank["ids"][ix]
                )
                blocks.append((x.cpu(), p.cpu(), bank["labels"][ix]))
    recipe = bank.get("selector_recipe", CONFIG["selector"])
    torch.manual_seed(recipe["seed"])
    return fit_selector(*(torch.cat(part) for part in zip(*blocks)), recipe)


def joint_loss(logits, features, teacher, y, correct, eligible, step, adv):
    ce = F.cross_entropy(logits, y, reduction="none")
    if adv:
        start = JOINT["adv_weight_start"]
        progress = (JOINT["source_step"] + step + 1) / JOINT["adv_ramp_steps"]
        weight = start + (1 - start) * min(1.0, progress)
        ce = weight * ce * eligible.float()
    else:
        ce = JOINT["clean_weight"] * ce.clamp_max(JOINT["clean_ce_cap"])
    # Summed over two backbones and two views. Divide by batch size in train_joint.
    return ce.sum() / 2 + TRAIN["feature_weight"] * feature_loss(features, teacher, correct) / 4


@torch.no_grad()
def validate(pipes, models, bank, device):
    counts = [0, 0]
    for arch, pipe in pipes.items():
        pipe.eval()
        for j, v in enumerate((NATIVE[arch], "clean")):
            for ix in bank["held"].split(8):
                rgb = pixels(bank, arch, v, ix, device)
                logits = pipe(models[arch], rgb, bank["ids"][ix], arch, seed=2)[0]
                counts[j] += int(logits.argmax(1).cpu().eq(bank["labels"][ix]).sum())
    return tuple(counts)


def train_joint(
    gen,
    pipes,
    models,
    bank,
    device,
    steps=JOINT["warmup_steps"] + JOINT["joint_steps"],
    warmup=JOINT["warmup_steps"],
):
    def snapshot():
        return (
            {k: p.detach().cpu().clone() for k, p in gen.adapters().items()},
            {a: state(pipe.repair) for a, pipe in pipes.items()},
        )

    lora = list(gen.adapters().values())
    heads = [p for pipe in pipes.values() for p in pipe.repair.parameters()]
    opt = torch.optim.AdamW(
        [dict(params=heads), dict(params=lora)], weight_decay=TRAIN["weight_decay"]
    )
    best_key = validate(pipes, models, bank, device)
    best = snapshot()
    for step in range(steps):
        joint = step >= warmup
        for param in lora:
            param.requires_grad_(joint)
        factor = 0.5 * (1 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = JOINT["repair_lr"] * factor
        opt.param_groups[1]["lr"] = JOINT["lora_lr"] * factor if joint else 0.0
        opt.zero_grad(set_to_none=True)
        batch = bank["fit"][
            indices_for_step(len(bank["fit"]), JOINT["batch_size"], TRAIN["seed"], step)
        ]
        for ix in batch.split(JOINT["microbatch"]):
            y = bank["labels"][ix].to(device)
            for col, (arch, pipe) in enumerate(pipes.items()):
                pipe.repair.train()
                model = models[arch]
                with torch.no_grad():
                    teacher_logits, teacher = capture(
                        model, pixels(bank, arch, "clean", ix, device)
                    )
                eligible = bank["mask"][ix, col].to(device)
                for v in ("clean", NATIVE[arch]):
                    rgb = pixels(bank, arch, v, ix, device)
                    logits, feat, _, _ = pipe(model, rgb, bank["ids"][ix], arch, seed=step % 2)
                    loss = joint_loss(
                        logits,
                        feat,
                        teacher,
                        y,
                        teacher_logits.argmax(1) == y,
                        eligible,
                        step,
                        v != "clean",
                    )
                    (loss / len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(heads + lora, JOINT["grad_clip"], error_if_nonfinite=True)
        opt.step()
        if (step + 1) % JOINT["validate_every"] == 0 or step + 1 == steps:
            key = validate(pipes, models, bank, device)
            if key > best_key:
                best_key, best = key, snapshot()
            print("update", step + 1, "held attack/clean counts", key, flush=True)
    gen.load_adapters(best[0])
    for a, pipe in pipes.items():
        pipe.repair.load_state_dict(best[1][a])
        pipe.eval().requires_grad_(False)
    return best[0]


@torch.no_grad()
def repair_bank(pipe, model, arch, bank, device):
    n = len(bank["ids"])
    # Keep full maps in host memory. Only minibatches move to the GPU.
    raw = torch.empty(3, n, 2048, 7, 7)
    pur = torch.empty_like(raw)
    strengths = torch.empty(3, n)
    for j, v in enumerate(VIEWS):
        for ix in torch.arange(n).split(8):
            x = pixels(bank, arch, v, ix, device)
            logits, h = capture(model, x)
            s = pipe.grid[pipe.router(descriptor(x, logits, arch)).argmax(1)]
            image = pipe.generator(x, bank["ids"][ix], s)
            raw[j, ix] = h.cpu()
            pur[j, ix] = capture(model, image)[1].cpu()
            strengths[j, ix] = s.cpu()
    return raw, pur, strengths


def build_repair(weights, device):
    width = weights["repair"]["position"].size(1)
    net = Repair(2048, width, min(8, width))
    net.load_state_dict(weights["repair"], strict=True)
    fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2048, 1000))
    fc[2].load_state_dict(weights["fc"], strict=True)
    return net.to(device).eval(), fc.to(device).eval().requires_grad_(False)


@torch.no_grad()
def held_counts(net, fc, bank, labels, held):
    net.eval()
    device = next(net.parameters()).device
    raw, pur, st = bank
    result = {}
    for j, name in enumerate(("clean", "target", "pgd")):
        total = 0
        for i in held.split(48):
            logits = fc(net(pur[j, i].to(device), raw[j, i].to(device), st[j, i].to(device)))
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Held logits")
            total += int(logits.argmax(1).cpu().eq(labels[i]).sum())
        result[name] = total
    return result


@torch.enable_grad()
def refine_repair(weights, bank, gp, device):
    torch.manual_seed(REFINE["seed"])
    net, fc = build_repair(weights, device)
    raw, pur, st = bank
    labels = torch.tensor(gp["train_labels"])
    train = torch.tensor(gp["fit"])
    held = torch.tensor(gp["held"])
    opt = torch.optim.AdamW(net.parameters(), lr=REFINE["lr"], weight_decay=TRAIN["weight_decay"])
    gen = torch.Generator().manual_seed(REFINE["seed"])
    baseline = held_counts(net, fc, bank, labels, held)
    history = []
    best_key = None
    for epoch in range(REFINE["epochs"] + 1):
        loss_sum = 0.0
        if epoch:
            net.train()
            for idx in torch.randperm(len(train), generator=gen).split(REFINE["batch_size"]):
                i = train[idx]
                teacher = raw[0, i].to(device)
                y = labels[i].to(device)
                with torch.no_grad():
                    valid = fc(teacher).argmax(1).eq(y)
                opt.zero_grad(set_to_none=True)
                for j in range(3):
                    z = net(pur[j, i].to(device), raw[j, i].to(device), st[j, i].to(device))
                    ce = F.cross_entropy(fc(z), y)
                    align = feature_loss(z, teacher, valid) / len(i)
                    loss = (ce + TRAIN["feature_weight"] * align) / 3
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite loss")
                    loss.backward()
                    loss_sum += float(loss.detach()) * len(i)
                nn.utils.clip_grad_norm_(
                    net.parameters(), REFINE["grad_clip"], error_if_nonfinite=True
                )
                opt.step()
        m = held_counts(net, fc, bank, labels, held) if epoch else baseline
        eligible = epoch == 0 or (
            m["clean"] >= baseline["clean"] - REFINE["max_accuracy_drop"] * len(held)
            and m["target"] >= baseline["target"] - REFINE["max_accuracy_drop"] * len(held)
            and m["pgd"] > baseline["pgd"]
        )
        key = (m["pgd"] + m["target"], m["pgd"], m["clean"], -epoch)
        if eligible and (best_key is None or key > best_key):
            best_key = key
            best = dict(epoch=epoch, repair=state(net))
        history.append(
            dict(
                epoch=epoch, eligible=eligible, loss=loss_sum / len(train) if epoch else None, **m
            )
        )
        print("[held]", history[-1], "best", best["epoch"])
    return best, history


def search_offsets(scores, predictions, labels):
    """Fit six offsets per backbone on the held-out clean, targeted and PGD views."""
    n = TRAIN["held"]
    x, p, y = scores.cpu().float(), predictions.cpu(), labels.cpu()
    if (
        x.shape != (3, n, 6)
        or p.shape != x.shape
        or y.shape != (n,)
        or not torch.isfinite(x).all()
        or p.min() < 0
        or p.max() >= 1000
    ):
        raise ValueError("Expected complete clean/target/PGD held bank")
    raw = x.argmax(-1)
    rows = {}
    zero = (0,) * 6

    def test(key):
        if key in rows:
            return rows[key]
        bias = [u / 1000 for u in key]
        acts = (x + x.new_tensor(bias)).argmax(-1)
        c, t, g = p.gather(-1, acts[..., None]).squeeze(-1).eq(y).sum(1).tolist()
        norm2 = sum(u * u for u in bias)
        row = {"bias": bias}
        row.update(
            clean=c,
            target=t,
            pgd=g,
            changes=int((acts != raw).sum()),
            objective=(t + g) / (2 * n) - CAL["penalty"] * norm2,
            eligible=key == zero or c >= rows[zero]["clean"] - CAL["max_clean_drop"],
        )
        rows[key] = row
        return row

    def rank(key):
        r = test(key)
        return (r["eligible"], round(r["objective"], 12), r["clean"], -r["changes"])

    # Search individual and paired shifts in thousandths of a logit.
    current = zero
    test(current)
    for step in CAL["step_sizes"]:
        for _ in range(CAL["rounds"]):
            candidates = [current]
            for a, b in combinations(range(7), 2):
                for sign in (-1, 1):
                    v = list(current)
                    v[a] += sign * step
                    if b < 6:
                        v[b] -= sign * step
                    if max(map(abs, v)) <= CAL["max_offset"]:
                        candidates.append(tuple(v))
            winner = max(candidates, key=rank)
            if winner == current:
                break
            current = winner
    for k, row in rows.items():
        row["selected"] = k == current
    return [u / 1000 for u in current], list(rows.values())


@torch.no_grad()
def calibrate(pipe, model, arch, bank, device):
    scores, preds = [], []
    for v in VIEWS:
        blocks = []
        for ix in bank["held"].split(8):
            x, p = candidates(
                pipe.generator,
                model,
                arch,
                pixels(bank, arch, v, ix, device),
                bank["ids"][ix],
                pipe.repair,
            )
            blocks.append((pipe.router(x).cpu(), p.cpu()))
        scores.append(torch.cat([b[0] for b in blocks]))
        preds.append(torch.cat([b[1] for b in blocks]))
    return search_offsets(torch.stack(scores), torch.stack(preds), bank["labels"][bank["held"]])[
        0
    ]


def validate_bank(bank):
    n = TRAIN["fit"] + TRAIN["held"]
    for part in ("fit", "held"):
        if bank[part].shape != (TRAIN[part],) or bank[part].dtype != torch.long:
            raise ValueError(f"Invalid training partition: {part}")
    if sorted(torch.cat([bank["fit"], bank["held"]]).tolist()) != list(range(n)):
        raise ValueError("The two training partitions must be disjoint and cover the bank")
    if (
        bank["ids"].shape != (n,)
        or bank["ids"].dtype != torch.long
        or bank["ids"].unique().numel() != n
    ):
        raise ValueError("Expected distinct integer sample IDs")
    y = bank["labels"]
    if y.shape != (n,) or y.dtype != torch.long or y.min() < 0 or y.max() >= 1000:
        raise ValueError("Invalid ImageNet class indices")
    if bank["mask"].shape != (n, 2) or bank["mask"].dtype != torch.bool:
        raise ValueError("Expected a Boolean eligibility mask per backbone")
    for key in ["clean"] + [f"{a}_{v}" for a in ARCHES for v in VIEWS[1:]]:
        if bank[key].shape != (n, 3, 224, 224) or bank[key].dtype != torch.float32:
            raise ValueError(f"Invalid image tensor: {key}")
    if "strengths" in bank and tuple(bank["strengths"]) != STRENGTHS:
        raise ValueError("Training strengths differ from configuration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--pmf", type=Path, required=True)
    parser.add_argument("--classifier-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("weights/retrained.pt"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    configure()
    device = torch.device(args.device)
    bank = torch.load(args.bank, weights_only=True, map_location="cpu", mmap=True)
    validate_bank(bank)
    models = {a: classifier(a, args.classifier_dir).to(device) for a in ARCHES}
    gen = Generator(args.pmf).to(device)
    gen.load_adapters(bank["source_lora"])
    router = selector(bank, gen, models, device).to(device)
    torch.manual_seed(TRAIN["seed"])
    pipes = {a: Purifier(gen, router, Repair(), [0.0] * 6).to(device) for a in ARCHES}
    adapters = train_joint(gen, pipes, models, bank, device)
    policies = {}
    for a, pipe in pipes.items():
        model = models[a]
        maps = repair_bank(pipe, model, a, bank, device)
        fields = dict(repair=state(pipe.repair), fc=state(model.backbone.fc))
        split = dict(
            train_labels=bank["labels"].tolist(),
            fit=bank["fit"].tolist(),
            held=bank["held"].tolist(),
        )
        best, _ = refine_repair(fields, maps, split, device)
        del maps
        pipe.repair.load_state_dict(best["repair"])
        best["bias"] = calibrate(pipe, model, a, bank, device)
        policies[a] = best
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        torch.save(
            dict(
                adapter_state=adapters,
                lora=CONFIG["lora"],
                router=state(router),
                policies=policies,
                strengths=STRENGTHS,
                noise=0,
            ),
            f,
        )


if __name__ == "__main__":
    main()
