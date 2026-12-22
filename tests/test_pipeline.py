"""CPU tests for the ImageNet pipeline using synthetic inputs."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

import torch
from torch import nn


from archs import Repair, Router, state
from configs import ARCHES
from attacks import attack
from prepare import training_rows, build_bank
from purifier import Purifier
from dataset import validation_ids
from test import summarize
from train import (
    fit_selector,
    train_joint,
    candidates,
    search_offsets,
    refine_repair,
    validate_bank,
)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layer4 = nn.Conv2d(3, 8, 1)
        self.backbone.avgpool = nn.AdaptiveAvgPool2d(1)
        self.backbone.fc = nn.Linear(8, 1000)

    def forward(self, x):
        b = self.backbone
        return b.fc(b.avgpool(b.layer4(x)).flatten(1))


class TinyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.5))
        self.calls = 0

    def adapters(self):
        return {"gain": self.gain}

    def load_adapters(self, s):
        self.load_state_dict(s)

    def forward(self, x, ids, s, seed=0):
        self.calls += 1
        return x * (1 - self.gain * s[:, None, None, None])


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(2)
        self.x = torch.rand(3, 3, 7, 7)
        self.ids = torch.arange(3)
        self.y = torch.tensor([1, 2, 3])
        self.net = TinyClassifier().eval().requires_grad_(False)
        self.gen = TinyGenerator()

    def test_metrics(self):
        ids, _ = validation_ids()
        pair = ids[:2]
        rows = [
            dict(
                architecture=a,
                view=v,
                sample_id=i,
                label=y,
                strength=0.22,
                prediction=y if v == "clean" or y == 0 else 0,
            )
            for a in ARCHES
            for v in ("clean", "pgd100", "autoattack", "targetpgd40")
            for i, y in pair
        ]
        for scores in summarize(rows, pair).values():
            self.assertEqual(scores, [100, 50, 50, 50, 50])
        for bad in [rows[:-1], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                summarize(bad, pair)

    def test_one_call_and_zero_init(self):
        router = Router(torch.zeros(18), torch.ones(18))
        pipe = Purifier(self.gen, router, Repair(8, 8, 2), [0, 0, 10, 0, 0, 0])
        logits, _, strength, _ = pipe(self.net, self.x, self.ids, ARCHES[0])
        self.assertEqual(self.gen.calls, 1)
        torch.testing.assert_close(strength, torch.full((3,), 0.22))
        torch.testing.assert_close(logits, self.net(self.x * (1 - 0.5 * 0.22)))
        logits.sum().backward()
        self.assertIsNotNone(self.gen.gain.grad)
        self.assertIsNotNone(pipe.repair.output.weight.grad)
        self.assertTrue(all(p.grad is None for p in router.parameters()))

    def test_pgd(self):
        for name, budget in [("pgd100", 4), ("targetpgd40", 16)]:
            x = self.x[:1]
            adv = attack(self.net, x, self.y[:1], 0, ARCHES[0], name)
            self.assertLessEqual((adv - x).abs().max().item(), budget / 255 + 1e-6)
            self.assertGreater((adv - x).abs().max().item(), 0.0)

    def test_training(self):
        x, p = candidates(self.gen, self.net, ARCHES[0], self.x, self.ids)
        self.assertEqual(self.gen.calls, 6)
        router = fit_selector(x, p, self.y, dict(lr=0.001, epochs=1, batch_size=2, seed=0))
        pipes = {a: Purifier(self.gen, router, Repair(8, 8, 2), [0] * 6) for a in ARCHES}
        bank = dict(
            clean=self.x,
            resnet50_pgd100=self.x,
            resnet152_targetpgd40=self.x,
            mask=torch.ones(3, 2, dtype=torch.bool),
            ids=self.ids,
            labels=self.y,
            fit=torch.tensor([0, 1]),
            held=torch.tensor([2]),
        )
        train_joint(
            self.gen, pipes, dict.fromkeys(ARCHES, self.net), bank, "cpu", steps=2, warmup=1
        )
        self.assertIsNotNone(self.gen.gain.grad)

    def test_refine(self):
        weights = dict(repair=state(Repair(2048, 8, 8)), fc=state(nn.Linear(2048, 1000)))
        x = torch.randn(3, 3, 2048, 1, 1)
        split = dict(train_labels=[0, 1, 2], fit=[0, 1], held=[2])
        best, history = refine_repair(weights, (x, x, torch.full((3, 3), 0.22)), split, "cpu")
        self.assertEqual(len(history), 7)
        self.assertTrue(history[best["epoch"]]["eligible"])

    def test_prepare(self):
        with TemporaryDirectory() as tmp, patch.dict("configs.TRAIN", fit=1, held=1):
            root = Path(tmp)
            csvfile = root / "train.csv"
            for n in range(2):
                Image.new("RGB", (8, 8), (n * 255, 40, 10)).save(root / f"{n}.png")
            csvfile.write_text(
                "sample_id,relative_path,label,split\n20,0.png,4,fit\n30,1.png,6,held\n"
            )
            rows = training_rows(root, csvfile)
            with patch("prepare.attack", side_effect=lambda model, x, *args: x):
                bank = build_bank(
                    rows,
                    self.gen,
                    dict.fromkeys(ARCHES, self.net),
                    {"source_lora": state(self.gen)},
                    "cpu",
                )
            validate_bank(bank)
            self.assertEqual(bank["ids"].tolist(), [20, 30])
            bank["held"] = bank["fit"]
            with self.assertRaises(ValueError):
                validate_bank(bank)
            csvfile.write_text(
                "sample_id,relative_path,label,split\n20,0.png,4,fit\n30,0.png,4,held\n"
            )
            with self.assertRaises(ValueError):
                training_rows(root, csvfile)

    def test_calibrate(self):
        x = torch.zeros(3, 1000, 6)
        p = torch.ones_like(x, dtype=torch.long)
        p[0] = 0
        p[1:, :, 1] = 0
        offsets, _ = search_offsets(x, p, torch.zeros(1000, dtype=torch.long))
        self.assertEqual(torch.tensor(offsets).argmax().item(), 1)


if __name__ == "__main__":
    unittest.main()
