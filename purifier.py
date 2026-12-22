"""One pixel-space prediction, followed by conditional feature repair."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision import models as tv

from configs import CONFIG, ARCHES, STRENGTHS
from archs import (
    ImageNetClassifier,
    LoRALinear,
    Repair,
    Router,
    capture,
    classify_feature,
    descriptor,
)
from models.pmfDiT import pmfDiT_L_16


def configure():
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def classifier(arch, folder=None):
    weights = tv.get_model_weights(arch).IMAGENET1K_V1
    if folder is None:
        backbone = tv.get_model(arch, weights=weights)
    else:
        file = Path(folder) / weights.url.split("/")[-1]
        backbone = tv.get_model(arch, weights=None)
        backbone.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return ImageNetClassifier(backbone).eval().requires_grad_(False)


class Generator(nn.Module):
    """Pixel MeanFlow L/16 with low-rank attention and MLP projections."""

    def __init__(self, path, amp=True):
        super().__init__()
        self.amp = amp
        self.pmf = nn.Module()
        self.pmf.net = net = pmfDiT_L_16(eval_mode=True)
        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if "net.rope_freqs" not in weights:
            weights["net.rope_freqs"] = net.rope_freqs
        self.pmf.load_state_dict(weights, strict=True)
        self.pmf.requires_grad_(False)
        lora = CONFIG["lora"]
        for index in lora["blocks"]:
            block = net.u_heads[index]
            for group, names in [
                (block.attn, ("q_proj", "k_proj", "v_proj", "out_proj")),
                (block.mlp, ("w1", "w2", "w3")),
            ]:
                for name in names:
                    proj = getattr(group, name)
                    proj._flax_linear = LoRALinear(
                        proj._flax_linear, rank=lora["rank"], alpha=lora["alpha"], dropout=0.0
                    )
        self.eval()
        if len(self.adapters()) != 14 * len(lora["blocks"]):
            raise ValueError("Unexpected L/16 adapter topology")

    def adapters(self):
        return {k: v for k, v in self.named_parameters() if ".lora_" in k}

    @torch.no_grad()
    def load_adapters(self, state):
        params = self.adapters()
        if params.keys() != state.keys():
            raise ValueError("Incompatible LoRA keys")
        for k, v in params.items():
            if state[k].shape != v.shape:
                raise ValueError(k)
            v.copy_(state[k])

    def forward(self, rgb, ids, strength, seed=0):
        # Draw the same noise for a given image ID and seed, independent of batch order.
        x = F.interpolate(rgb, (256, 256), mode="bicubic", align_corners=False, antialias=True)
        x = x.clamp(0, 1) * 2 - 1
        eps = torch.stack(
            [
                torch.randn(
                    x.shape[1:],
                    device=x.device,
                    generator=torch.Generator(device=x.device).manual_seed(
                        (seed + int(i) * 1000003) % (2**31 - 1)
                    ),
                )
                for i in ids.cpu().tolist()
            ]
        )
        net = self.pmf.net
        # Interpolate each image at its selected strength.
        z = torch.empty_like(x)
        for s in STRENGTHS:
            mask = strength == s
            z[mask] = (1 - s) * x[mask] + s * eps[mask]
        if not torch.isin(strength, x.new_tensor(STRENGTHS)).all():
            raise ValueError("Strength outside six-bin grid")
        labels = torch.full((len(x),), 1000, dtype=torch.long, device=x.device)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.amp and x.is_cuda):
            tokens = net._build_sequence(
                z,
                strength,
                torch.ones_like(strength),
                torch.full_like(strength, 0.2),
                torch.full_like(strength, 0.7),
                labels,
            )
            for block in net.shared_blocks:
                tokens = block(tokens, net.rope_freqs)
            for block in net.u_heads:
                if torch.is_grad_enabled() and tokens.requires_grad:
                    tokens = checkpoint(block, tokens, net.rope_freqs, use_reentrant=False)
                else:
                    tokens = block(tokens, net.rope_freqs)
            image = net.unpatchify(net.u_final_layer(tokens[:, net.prefix_tokens :]))
        return ((image.float() + 1) / 2).clamp(0, 1)


class Purifier(nn.Module):
    def __init__(self, generator, router, repair, bias):
        super().__init__()
        self.generator = generator
        self.router = router.eval().requires_grad_(False)
        self.repair = repair
        offsets = torch.as_tensor(bias, dtype=torch.float32)
        if offsets.shape != (6,) or not torch.isfinite(offsets).all():
            raise ValueError("Expected six finite logit offsets")
        self.register_buffer("offsets", offsets)
        self.register_buffer("grid", torch.tensor(STRENGTHS))

    def forward(self, model, rgb, ids, arch, seed=0):
        with torch.no_grad():
            original, raw = capture(model, rgb)
            scores = self.router(descriptor(rgb, original, arch))
            strength = self.grid[(scores + self.offsets).argmax(1)]
        restored = self.generator(rgb, ids, strength, seed)
        _, purified = capture(model, restored)
        features = self.repair(purified, raw, strength)
        logits = classify_feature(model, features)
        return logits, features, strength, original


def load_pipeline(generator, weights, arch):
    if tuple(weights["strengths"]) != STRENGTHS or weights["noise"] != 0 or arch not in ARCHES:
        raise ValueError("Incompatible Table I checkpoint")
    if weights.get("lora", {"blocks": [4, 5, 6, 7], "rank": 8, "alpha": 8}) != CONFIG["lora"]:
        raise ValueError("LoRA configuration differs from checkpoint")
    generator.load_adapters(weights["adapter_state"])
    selector = weights["router"]
    router = Router(torch.zeros(18), torch.ones(18))
    router.load_state_dict(selector)
    spec = weights["policies"][arch]
    repair = Repair()
    repair.load_state_dict(spec["repair"])
    return Purifier(generator, router, repair, spec["bias"]).eval().requires_grad_(False)
