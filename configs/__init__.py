"""Shared ImageNet settings."""

from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((HERE / "imagenet.yaml").read_text(encoding="utf8"))
ARCHES = ("resnet50", "resnet152")
STRENGTHS = tuple(CONFIG["strengths"])
ATTACKS = CONFIG["attacks"]
TRAIN = CONFIG["training"]
VIEWS = ("clean", "pgd100", "autoattack", "targetpgd40")

if (
    len(STRENGTHS) != 6
    or tuple(sorted(set(STRENGTHS))) != STRENGTHS
    or TRAIN["base_strength"] not in STRENGTHS
):
    raise ValueError("Expected six distinct sorted strengths including base_strength")
if set(TRAIN["attack_by_backbone"]) != set(ARCHES) or not set(
    TRAIN["attack_by_backbone"].values()
) <= {"pgd100", "targetpgd40"}:
    raise ValueError("Specify a PGD training view for each ResNet")
