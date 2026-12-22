# pMF-Purify

**One-Step Adversarial Purification via Adaptive Strength Selection and Discriminative Feature Repair**

This repository contains the ImageNet experiments for pMF-Purify in Table I. The [purifier](purifier.py) selects a strength from the input and the frozen classifier's predictions. Pixel MeanFlow restores the image in one network evaluation. The [repair module](archs.py) uses the selected strength and the change in features to adjust the classifier's representation.

## Results

Top-1 accuracy (%) on 1,000 ImageNet validation images, one per class. Attacks are generated against the original classifier before purification. Mean3 averages the three attack columns.

| Classifier | Clean | PGD-100 | AutoAttack | Random-target PGD-40 | Mean3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 69.20 | 68.60 | 67.60 | 67.90 | 68.03 |
| ResNet-152 | 74.10 | 66.70 | 67.90 | 72.40 | 69.00 |

## Setup

Use Python 3.10+, Git, and a matching PyTorch and torchvision installation with CUDA support. Run commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The CPU tests run with small synthetic models. For evaluation, place [pMF-L-16.pt](https://huggingface.co/Lyy0725/pMF/blob/main/pMF-L-16.pt) and the trained pMF-Purify checkpoint in `weights/`. The checkpoint contains the LoRA weights, selector, and per-classifier repair weights and offsets. This archive contains source code and the validation index. Supply the trained checkpoint for evaluation or the source adapters for training. Torchvision loads IMAGENET1K_V1 classifier weights automatically. For local checkpoints, pass `--classifier-dir DIR` with the torchvision filenames.

## Evaluation

```bash
python test.py --val /data/imagenet/val --pmf weights/pMF-L-16.pt --weights weights/table1.pt
```

The default command evaluates both backbones and writes `results/predictions.csv`. Add `--arch resnet50 --limit 2 --output results/smoke.csv` for a short run. Choose a new output path for each run. CUDA inference uses BF16 for the generator by default. Pass `--fp32` for full precision.

- Organize the 50,000 validation images as `val/<WNID>/<filename>`. [val1000.csv](configs/val1000.csv) lists zero-based ImageFolder indices and labels. The original sort order matters. With the original evaluation manifest, pass `--manifest manifest.json` to verify paths and SHA-256 hashes.
- The classifier receives 224 × 224 RGB images. The generator operates at 256 × 256.
- PGD-100 uses an ℓ∞ budget of 4/255 and a step size of 1/255. AutoAttack uses the same budget. Random-target PGD-40 uses a budget of 16/255 and a step size of 0.4/255. Both PGD runs start from the clean image and return the last iterate. This implementation generates inputs one image at a time. The original PGD cache used batches of up to 16.

## Training

The training entry point starts at the source purifier checkpoint. [imagenet.yaml](configs/imagenet.yaml) specifies the training views, optimization schedule and calibration settings.

```bash
python prepare.py --train /data/imagenet/train --source weights/source.pt --pmf weights/pMF-L-16.pt --output data/train.pt
python train.py --bank data/train.pt --pmf weights/pMF-L-16.pt --output weights/retrained.pt
python test.py --val /data/imagenet/val --pmf weights/pMF-L-16.pt --weights weights/retrained.pt --output results/retrained.csv
```

`source.pt` is a PyTorch dictionary with `source_lora`, the adapter state at update 4,000 keyed by `Generator.adapters()`. It can also contain a trained `router` state or a `selector_recipe` with `seed`, `lr`, `epochs` and `batch_size`. Without a saved selector, training uses offline classification outcomes for all six strengths.

`prepare.py` samples a new training split with a fixed seed and saves the selected rows alongside the tensor bank. To reuse a particular split, add `--manifest train.csv` with columns `sample_id,relative_path,label,split`. Use distinct IDs, zero-based class labels, 4,000 `fit` rows and 1,000 `held` rows from ImageNet training. Reproducing the paper's training split requires its original manifest. The bank occupies about 15 GB. Refinement uses about 12 GB of host memory for feature maps per backbone, one backbone at a time. If you already have a prepared bank, start at `train.py`.

1. For selector fitting and joint adaptation, pair clean images with PGD-100 on ResNet-50 and random-target PGD-40 on ResNet-152. Warm up the repair modules for 500 updates, then train them jointly with rank-8 LoRA for 2,500 updates.
2. Freeze the generator and train each repair module for up to six epochs on equally weighted clean, targeted and untargeted views. Keep the initial checkpoint as a candidate. Later candidates must improve held-out PGD accuracy and limit any drop in clean or targeted accuracy to 0.5 percentage points.
3. Fit per-classifier selector offsets on the held-out training images. The search optimizes mean targeted and untargeted accuracy with an L2 penalty and allows at most five fewer correct clean predictions.

The shell wrappers `train.sh` and `test.sh` accept the same arguments as the Python entry points.

## Acknowledgments

The Pixel MeanFlow backbone retains its [MIT license](models/LICENSE). The training and evaluation entry points follow the layout of [InstantPure](https://github.com/antony090/InstantPure). We use [AutoAttack](https://github.com/fra31/auto-attack) for evaluation.
