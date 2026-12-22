"""pMF-Purify components for the two ImageNet classifiers in Table I."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from configs import ARCHES, STRENGTHS

FEATURES = 15


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_B = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.enabled = True

        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        return base_out + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling


class ImageNetClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, image_size: int = 224) -> None:
        super().__init__()
        self.backbone = backbone
        self.image_size = int(image_size)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        if x01.shape[-2:] != (self.image_size, self.image_size):
            x01 = F.interpolate(
                x01,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return self.backbone((x01 - self.mean) / self.std)


def input_features(images, logits):
    images, logits = images.float(), logits.float()
    probability = logits.softmax(1)
    top = probability.topk(2, dim=1).values
    raw_top = logits.topk(2, dim=1).values
    entropy = -(probability * probability.clamp_min(1e-12).log()).sum(1) / math.log(
        logits.shape[1]
    )
    confidence = torch.stack(
        (
            top[:, 0],
            top[:, 1],
            top[:, 0] - top[:, 1],
            entropy,
            raw_top[:, 0] - raw_top[:, 1],
            logits.std(1, unbiased=False),
        ),
        1,
    )
    statistics = torch.cat(
        (
            images.mean((-2, -1)),
            images.std((-2, -1), unbiased=False),
            (images[..., 1:] - images[..., :-1]).abs().mean((1, 2, 3))[:, None],
            (images[..., 1:, :] - images[..., :-1, :]).abs().mean((1, 2, 3))[:, None],
            (images - F.avg_pool2d(images, 3, stride=1, padding=1))
            .abs()
            .mean((1, 2, 3))[:, None],
        ),
        1,
    )
    features = torch.cat((statistics, confidence), 1)
    if features.shape != (len(images), FEATURES) or not bool(features.isfinite().all()):
        raise ValueError("Invalid 15-dimensional features")
    return features


class Router(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("scale", scale.float().clamp_min(1e-6))
        self.network = nn.Sequential(
            nn.Linear(len(mean), 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 6)
        )

    def forward(self, value):
        return self.network((value - self.mean) / self.scale)


def capture(classifier, rgb):
    values = []
    handle = classifier.backbone.layer4.register_forward_hook(
        lambda module, inputs, output: values.append(output)
    )
    try:
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            logits = classifier(rgb.float()).float()
    finally:
        handle.remove()
    if len(values) != 1 or logits.shape != (len(rgb), 1000):
        raise ValueError("Expected one ResNet layer4 feature map and ImageNet logits")
    if not bool(logits.detach().isfinite().all()) or not bool(
        values[0].detach().isfinite().all()
    ):
        raise FloatingPointError("Nonfinite frozen classifier feature/logits")
    return logits, values[0]


def classify_feature(classifier, feature):
    logits = classifier.backbone.fc(classifier.backbone.avgpool(feature).flatten(1)).float()
    if not bool(logits.detach().isfinite().all()):
        raise FloatingPointError("Nonfinite repaired classifier logits")
    return logits


class Repair(nn.Module):
    def __init__(self, channels=2048, width=256, heads=8):
        super().__init__()
        self.project = nn.Conv2d(2 * channels, width, 1)
        self.norm = nn.LayerNorm(width)
        self.position = nn.Parameter(torch.zeros(1, width, 7, 7))
        self.strength = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    heads,
                    2 * width,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(2)
            ]
        )
        self.output = nn.Conv2d(width, channels, 1)
        self.gate = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, purified, observed, strength):
        if purified.shape != observed.shape or strength.shape != (len(purified),):
            raise ValueError("Repair conditioning shape differs")
        x = self.project(torch.cat((purified, observed - purified), 1))
        x = x + F.interpolate(self.position, x.shape[-2:], mode="bilinear", align_corners=False)
        shape = x.shape
        sequence = self.norm(x.flatten(2).transpose(1, 2))
        sequence = sequence + self.strength(((strength - 0.25) / 0.15)[:, None])[:, None]
        for block in self.blocks:
            sequence = block(sequence)
        x = sequence.transpose(1, 2).reshape(shape)
        return purified + self.gate(x).sigmoid() * self.output(x)


def feature_loss(repaired, teacher, teacher_correct):
    # Squared distance between unit feature vectors at each spatial location.
    distance = (
        (F.normalize(repaired, dim=1) - F.normalize(teacher.detach(), dim=1))
        .square()
        .sum(1)
        .mean((1, 2))
    )
    return (distance * teacher_correct.float()).sum()


def state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def descriptor(rgb, logits, arch):
    # Descriptor: 15 statistics, one zero time coordinate and a two-way classifier ID.
    statistics = input_features(rgb, logits)
    context = statistics.new_zeros(len(rgb), 3)
    context[:, 1 + ARCHES.index(arch)] = 1
    return torch.cat((statistics, context), 1)
