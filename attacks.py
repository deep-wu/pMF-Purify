"""Generate ImageNet attacks against the frozen source classifier."""

import hashlib
import json
import random
import numpy as np
import torch
from torch.nn import functional as F
from configs import ATTACKS


def seed_for(i, condition):
    tag = dict(protocol="cross-backbone-completion-v1", sample_id=int(i), condition=condition)
    key = json.dumps(tag, sort_keys=True, separators=(",", ":")).encode()
    return 1 + int(hashlib.sha256(key).hexdigest()[:15], 16) % (2**31 - 2)


def attack(model, x, y, i, arch, view):
    if view == "clean":
        return x
    params = ATTACKS[view]
    budget = params["eps_255"]
    seed = seed_for(i, f"r{arch[6:]}_{view}_linf{budget:g}")
    if view == "autoattack":
        from autoattack import AutoAttack

        with torch.random.fork_rng(devices=[x.device.index or 0] if x.is_cuda else []):
            host = random.getstate(), np.random.get_state()
            try:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                aa = AutoAttack(
                    model,
                    norm="Linf",
                    eps=budget / 255,
                    version=params["version"],
                    device=str(x.device),
                    seed=seed,
                    verbose=False,
                )
                return aa.run_standard_evaluation(x, y, bs=1).detach()
            finally:
                random.setstate(host[0])
                np.random.set_state(host[1])
    if view not in ("pgd100", "targetpgd40"):
        raise ValueError(view)
    targeted = view == "targetpgd40"
    steps, eps = params["steps"], budget / 255
    alpha = (-1 if targeted else 1) * params["step_255"] / 255
    if targeted:
        offset = torch.randint(1, 1000, y.shape, generator=torch.Generator().manual_seed(seed))
        y = (y + offset.to(y.device)) % 1000
    adv = x.detach().clone()
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(adv).float(), y, reduction="sum")
        grad = torch.autograd.grad(loss, adv)[0]
        if not torch.isfinite(grad).all():
            raise FloatingPointError("Invalid classifier gradient")
        adv = torch.minimum(
            torch.maximum(adv.detach() + alpha * grad.sign(), x - eps), x + eps
        ).clamp(0, 1)
    return adv.detach()
