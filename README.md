# Robustness Evaluation of Transfer Learning Models under Distribution Shifts

### A Case Study on Camera-Trap Animal Classification (iWildCam)

**Computer Vision final project**  
Team: **Xia Yutong**, **Liu Zixin**, **Zhang Hanxi**

This repository implements a controlled comparison of a from-scratch baseline CNN,
ImageNet-pretrained ResNet50, and ImageNet-pretrained ViT-B/16 on camera-trap
animal classification. The study asks a single question:

> When the testing distribution changes, which architecture retains more reliable
> performance, and what is the accuracy / parameter / speed trade-off?

The implementations match the proposal: iWildCam/WILDS, stratified few-shot
sampling of the official training split, ID/OOD evaluation, macro-F1, confusion
matrices, Grad-CAM, error galleries, and an efficiency benchmark.

---

## 1. Project summary

| Item | Implementation |
| --- | --- |
| Dataset | iWildCam / WILDS camera-trap images; label space derived from metadata/categories |
| Training data | Deterministic, class-stratified subset of the official `train` split |
| Validation | Deterministic, class-stratified hold-out from the sampled training split |
| ID test | Official `id_test` split (unchanged) |
| OOD test | Official `test` split (unchanged) |
| Baseline | Small CNN trained from scratch |
| ConvNet | ResNet50, ImageNet `IMAGENET1K_V1` pre-training |
| Transformer | ViT-B/16, ImageNet `IMAGENET1K_V1` pre-training |
| Main metrics | Accuracy, balanced accuracy, macro-F1, ID-minus-OOD generalization gap |
| Robustness analyses | Confusion matrices, top confusions, Grad-CAM, OOD error gallery |
| Efficiency | Parameter count, FP32 model size, batch-1 and batch-32 FPS |
| Input | 224×224 RGB images with ImageNet normalisation |

The main design principle is **one controlled protocol, three backbones**. All
three main runs inherit identical epochs, optimizer, learning rate, batch size,
augmentation, seed, and label-space settings from
[`configs/base.yaml`](configs/base.yaml). Model-specific files only select the
architecture, pre-training flag, and run directory.

---

## Results at a glance

The main experiments are complete. The table below is generated from the real
evaluation outputs. The final report is submitted separately and is intentionally
not tracked in this repository; result figures and the source comparison table
remain under [`report/`](report/).

| Model | Params (M) | ID Acc | OOD Acc | ID Macro-F1 | OOD Macro-F1 | Acc Gap (pp) | F1 Gap (pp) | FPS (batch 32) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN | 1.21 | 6.65% | 1.77% | 0.0241 | 0.0086 | +4.88 | +1.56 | 2910 |
| ResNet50 | 23.88 | 45.50% | 47.16% | 0.1567 | 0.0898 | -1.66 | +6.69 | 1457 |
| ViT-B/16 | 85.94 | 48.36% | 52.25% | 0.1622 | 0.0977 | -3.89 | +6.45 | 526 |

ViT-B/16 is the strongest model on accuracy and macro-F1, while ResNet50 is a
much cheaper model with close accuracy. OOD accuracy is higher than ID accuracy
for the pre-trained models, but macro-F1 and balanced accuracy drop. This is
explained by class composition: the empty class is 33.0% of OOD versus 24.6% of
ID, and the pre-trained models recognise it more reliably on OOD. Accuracy alone
therefore overstates robustness; the class-balanced metrics are the relevant
evidence under shift.

---

## 2. Repository layout

```text
.
├── camtrapro/
│   ├── config.py          # YAML inheritance and --set overrides
│   ├── datasets.py        # manifest dataset, transforms, deterministic loaders
│   ├── prepare_data.py    # stratified manifest builder + WILDS metadata reader
│   ├── models.py          # baseline CNN, ResNet50, ViT-B/16, freeze logic
│   ├── engine.py          # training/inference loops, checkpoints, metrics glue
│   ├── metrics.py         # accuracy, macro-F1, confusion artefacts, gap
│   ├── train.py           # training CLI
│   ├── evaluate.py        # ID/OOD evaluation CLI
│   ├── benchmark.py       # parameter and FPS benchmark CLI
│   ├── gradcam.py         # Grad-CAM for CNN maps and ViT tokens
│   ├── explain.py         # Grad-CAM visualisation and sample selection
│   ├── error_gallery.py   # OOD error gallery
│   ├── compare.py         # combined comparison table and plots
│   ├── synthetic.py       # toy smoke-test dataset generator
│   └── utils.py           # seeds, devices, logging, environment reporting
├── configs/               # base protocol, data configs, three model configs
├── data/                  # dataset instructions; data files are git-ignored
├── checkpoints/           # checkpoint instructions; weights are git-ignored
├── report/                # result figures, comparison table, and report builder
├── tests/                 # pytest unit tests
├── requirements.txt
├── requirements-dev.txt
├── requirements-data.txt
├── pyproject.toml
└── README.md
```

Generated artifacts go under `outputs/`:

```text
outputs/
├── baseline_cnn/
├── resnet50/
├── vit_b16/
├── benchmark/
└── figures/
```

Each run directory contains `checkpoint_best.pt`, `checkpoint_last.pt`,
`history.json`, `training_summary.json`, `config.yaml`, `parameters.json`,
`environment.json`, and `train.log`. Evaluation adds `evaluation/`; Grad-CAM and
error analysis add `explain/` and `errors/`.

---

## 3. Requirements

### Software / environment

- Python **3.10–3.13**
- PyTorch **≥ 2.2** and torchvision **≥ 0.17** (tested with Python 3.13.9,
  PyTorch 2.10.0+cu128, torchvision 0.25.0)
- NumPy, pandas, Pillow, matplotlib, scikit-learn, PyYAML, tqdm
- Optional: `wilds` for downloading the benchmark

Install a CUDA-enabled PyTorch build that matches your driver first, following
the [official selector](https://pytorch.org/get-started/locally/). Then:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional editable install (also exposes `camtrapro-*` console commands):

```bash
pip install -e .
```

The package can also be run without installation from the repository root:

```bash
python -m camtrapro.train --config configs/resnet50.yaml
```

### Downloading iWildCam / WILDS

The dataset is not redistributed here. Download it with the
[WILDS toolkit](https://wilds.stanford.edu/get_started/). The iWildCam archive is
large. Plan disk space before starting.

```bash
pip install -r requirements-data.txt
python -c "from wilds import get_dataset; get_dataset(dataset='iwildcam', root_dir='data/raw', download=True)"
```

This should produce:

```text
data/raw/iwildcam_v2.0/
  train/              # WILDS stores every image in this one folder
  metadata.csv        # split, location, y, filename, ...
  categories.csv      # y, name
```

The WILDS iWildCam archive is large (roughly 12 GB compressed), so plan disk
space accordingly. See [`data/README.md`](data/README.md) for the expected layout
and split mapping. If your download path differs, edit the three `source.*` path
fields in [`configs/data_iwildcam.yaml`](configs/data_iwildcam.yaml).

---

## 4. Dataset preparation

Build the deterministic manifest:

```bash
python -m camtrapro.prepare_data --config configs/data_iwildcam.yaml
```

The default configuration:

- maps official `train` → sampled training data,
- maps official `id_test` → ID evaluation,
- maps official `test` → OOD evaluation,
- leaves the official ID/OOD test splits untouched,
- takes **50 images per class** from official `train` by default,
- holds out 10% of that sampled training pool, stratified by class, as validation.

The default few-shot budget is easy to change:

```yaml
sampling:
  max_train_per_class: 50   # 0 keeps every training image
```

`prepare_data` writes:

```text
data/processed/manifest.json        # concrete paths, labels, classes, split counts
data/processed/manifest_stats.json  # source counts, per-class support, overlap audit
```

The manifest is the single source of truth used by training and evaluation. It
stores concrete image paths rather than re-reading metadata, so every reported
split can be archived with the experiment. The audit checks for missing files and
for image-path overlap between splits; check the `overlaps` field before reporting
results.

The official WILDS `val` split is an OOD/transmutation validation split and is
intentionally not used here. The `id_val` split is in-distribution; it could be
mapped in a custom data config, but keeping the validation subset inside the
few-shot training pool makes model selection match the training regime.

---

## 5. Pretrained models

### ImageNet initialisations

| Model | torchvision entry point | Pre-training |
| --- | --- | --- |
| ResNet50 | `ResNet50_Weights.IMAGENET1K_V1` | ImageNet-1K `IMAGENET1K_V1` |
| ViT-B/16 | `ViT_B_16_Weights.IMAGENET1K_V1` | ImageNet-1K `IMAGENET1K_V1` |
| Baseline CNN | — | Trained from scratch |

torchvision downloads and caches these weights automatically when the config has
`model.pretrained: true`. The classification head is replaced with a dropout +
linear layer for the manifest's class count. No ImageNet labels are used after
initialisation.

### Project-trained checkpoints

The final iWildCam checkpoints are available from the
[v1.0.0 release](https://github.com/2936280157/Case-Study-on-Camera-Trap-Animal-Classification/releases/tag/v1.0.0).
Download them into `checkpoints/` before running evaluation.

| Run | Checkpoint |
| --- | --- |
| Baseline CNN | [baseline_cnn_best.pt](https://github.com/2936280157/Case-Study-on-Camera-Trap-Animal-Classification/releases/download/v1.0.0/baseline_cnn_best.pt) |
| ResNet50 | [resnet50_best.pt](https://github.com/2936280157/Case-Study-on-Camera-Trap-Animal-Classification/releases/download/v1.0.0/resnet50_best.pt) |
| ViT-B/16 | [vit_b16_best.pt](https://github.com/2936280157/Case-Study-on-Camera-Trap-Animal-Classification/releases/download/v1.0.0/vit_b16_best.pt) |

The ViT checkpoint is also available as five split parts plus
`join_vit_b16_parts.cmd` in the same release. The full file is simpler for testing.

The trained checkpoints are not committed to ordinary Git because they are large
(approximately 4.7 MB, 94 MB, and 343 MB). They are stored as Release assets.

See [`checkpoints/README.md`](checkpoints/README.md) for checkpoint contents and
validation metrics.

---

## 6. Training

Run the three main experiments, ideally sequentially on one GPU:

```bash
python -m camtrapro.train --config configs/baseline_cnn.yaml
python -m camtrapro.train --config configs/resnet50.yaml
python -m camtrapro.train --config configs/vit_b16.yaml
```

Each command:

1. loads `data/processed/manifest.json`,
2. builds the configured model and applies the shared training protocol,
3. evaluates on the stratified validation split after every epoch,
4. saves the best checkpoint by validation macro-F1 and the final checkpoint,
5. writes the resolved config, history, parameter counts, and environment details.

Useful options:

```bash
python -m camtrapro.train --config configs/resnet50.yaml --device cuda
python -m camtrapro.train --config configs/vit_b16.yaml --set train.epochs=20
```

### Feature extraction vs. full fine-tuning

The proposal also compares frozen feature extraction with full fine-tuning. The
following configs use the same data and optimisation protocol; only
`train.mode=linear` changes:

```bash
python -m camtrapro.train --config configs/resnet50_linear_probe.yaml
python -m camtrapro.train --config configs/vit_b16_linear_probe.yaml
```

In linear-probe mode the backbone is frozen and kept in evaluation mode (BatchNorm
statistics do not drift); only the classification head is optimised. Full
fine-tuning updates every parameter. The optimizer receives only parameters with
`requires_grad=True`.

### Controlled protocol

| Variable | Value (shared by all main runs) |
| --- | --- |
| Seed | 42 |
| Input size | 224×224, ImageNet normalisation |
| Train augmentation | Random resized crop, horizontal flip, colour jitter |
| Epochs | 10 |
| Batch size | 32 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Label smoothing | 0.1 |
| Schedule | Cosine decay with 1-epoch warm-up |
| Validation selection metric | Macro-F1 |
| Precision | AMP on CUDA |

These values live only in `configs/base.yaml`. The model configs do not override
them, which prevents accidental protocol drift. See
[`configs/resnet50_linear_probe.yaml`](configs/resnet50_linear_probe.yaml) for the
only intentional variant.

---

## 7. Evaluation

Evaluate a trained checkpoint on both configured test splits:

```bash
python -m camtrapro.evaluate --config configs/resnet50.yaml --checkpoint outputs/resnet50/checkpoint_best.pt --split all
```

`--split` accepts `all`, `val`, `id_test`, or `ood_test`. `all` uses the configured
`id_test` and `ood_test` splits. For each split, evaluation writes:

- `metrics_<split>.json` with accuracy, balanced accuracy, macro-F1, and per-class
  precision/recall/F1/support,
- `confusion_matrix_<split>.png` (row-normalised) and `.csv` (raw counts),
- `predictions_<split>.csv` with per-image confidence and correctness,
- `summary.json` with both test splits and the ID-minus-OOD generalization gap.

The generalization gap is defined as:

```text
accuracy_gap = ID accuracy − OOD accuracy
macro_f1_gap = ID macro-F1 − OOD macro-F1
```

A larger positive gap means the model is less robust under the distribution shift.
The script also reports the relative accuracy drop and balanced-accuracy gap.

---

## 8. Preparation for testing

This section contains the commands needed to reproduce the final test stage.

### If you trained the models yourself

```bash
python -m camtrapro.evaluate --config configs/baseline_cnn.yaml --checkpoint outputs/baseline_cnn/checkpoint_best.pt --split all
python -m camtrapro.evaluate --config configs/resnet50.yaml --checkpoint outputs/resnet50/checkpoint_best.pt --split all
python -m camtrapro.evaluate --config configs/vit_b16.yaml --checkpoint outputs/vit_b16/checkpoint_best.pt --split all
```

### If you downloaded checkpoints from GitHub Releases

```bash
# Download the files into checkpoints/ first.
python -m camtrapro.evaluate --config configs/resnet50.yaml --checkpoint checkpoints/resnet50_best.pt --split all
```

### Expected test-time assumptions

- The checkpoint's class count must match the manifest's class list.
- `id_test` and `ood_test` must be present in the manifest (the data prep command
  above creates them).
- `model.pretrained` can remain `true`; loading a checkpoint replaces the weights,
  but constructing the model may still trigger a cached ImageNet download if the
  weights are not cached. Use `--set model.pretrained=false` after the checkpoint
  is saved if you need a fully offline test run; the architecture and checkpoint
  load are identical.
- The default checkpoint is `outputs/<run_name>/checkpoint_best.pt`, so the
  `--checkpoint` flag is optional when working from the training output directory.
- No test images are used for model selection. Grad-CAM and the error gallery use
  saved test predictions, or recompute them if a valid cache is absent.

---

## 9. Efficiency benchmark

```bash
python -m camtrapro.benchmark --configs configs/baseline_cnn.yaml configs/resnet50.yaml configs/vit_b16.yaml
```

The benchmark measures:

- total and trainable parameter counts,
- parameter/buffer memory size in MB,
- FPS and latency at batch sizes 1 and 32 (configured in `benchmark.batch_sizes`),
- peak CUDA memory per batch.

It writes `outputs/benchmark/efficiency.json`, `efficiency.csv`, and
`efficiency.png`. By default the benchmark uses random initialisation: weight
values do not affect inference speed, and this avoids network downloads. Add
`--use-pretrained` to instantiate the ImageNet weights explicitly. `--num-classes`
can override the manifest class count for a quick architecture-only check.

---

## 10. Grad-CAM and error analysis

Generate Grad-CAM overlays for the highest-confidence OOD errors:

```bash
python -m camtrapro.explain --config configs/resnet50.yaml --checkpoint outputs/resnet50/checkpoint_best.pt --split ood_test --num-samples 12 --selection errors
```

`--selection` can be `errors`, `correct`, or `random`. The script saves individual
side-by-side input/overlay images, a contact sheet
`gradcam_grid_<split>.png`, and a JSON list of selected samples. Predictions are
read from `evaluation/predictions_<split>.csv` when present; otherwise they are
computed and cached. Use `--force-predictions` to recompute.

The Grad-CAM implementation handles both CNN feature maps (B, C, H, W) and ViT
token sequences (B, 1+N, C). For ViT the class token is removed before reshaping
the remaining patch tokens into their square grid; the final block's
layer-normalisation output is used as the token map.

Build a separate OOD error gallery:

```bash
python -m camtrapro.error_gallery --config configs/resnet50.yaml --checkpoint outputs/resnet50/checkpoint_best.pt --split ood_test --num-samples 16
```

The selected samples and their true/predicted labels, confidences, and image paths
are written to `errors/error_gallery_<split>.json` and the contact sheet to
`errors/error_gallery_<split>.png`.

---

## 11. Comparing runs and producing report figures

After evaluating the three main runs and benchmarking:

```bash
python -m camtrapro.compare
```

The command reads

```text
outputs/baseline_cnn/evaluation/summary.json
outputs/resnet50/evaluation/summary.json
outputs/vit_b16/evaluation/summary.json
outputs/benchmark/efficiency.json
```

and writes `outputs/figures/comparison.csv`, `comparison.json`, and
`comparison_id_ood.png` (ID/OOD accuracy, macro-F1, and generalization gap). To
compare linear probes instead:

```bash
python -m camtrapro.compare --runs resnet50 resnet50_linear_probe vit_b16_linear_probe
```

---

## 12. End-to-end smoke test (no iWildCam download)

The toy generator creates four coloured silhouettes on noisy backgrounds, with
day/clean train and ID images and night/blur/occlusion/noise OOD images. It is
only for verifying the code path.

```bash
python -m camtrapro.synthetic --root data/synthetic/raw --overwrite
python -m camtrapro.prepare_data --config configs/data_synthetic.yaml

python -m camtrapro.train --config configs/baseline_cnn.yaml --set data.manifest=data/synthetic/processed/manifest.json --set train.epochs=1 --set train.batch_size=8 --set eval.batch_size=16 --set data.num_workers=0 --set paths.output_root=outputs/synthetic

python -m camtrapro.evaluate --config configs/baseline_cnn.yaml --checkpoint outputs/synthetic/baseline_cnn/checkpoint_best.pt --set data.manifest=data/synthetic/processed/manifest.json --set data.num_workers=0 --set paths.output_root=outputs/synthetic --split all

python -m camtrapro.explain --config configs/baseline_cnn.yaml --checkpoint outputs/synthetic/baseline_cnn/checkpoint_best.pt --set data.manifest=data/synthetic/processed/manifest.json --set data.num_workers=0 --set paths.output_root=outputs/synthetic --split ood_test --num-samples 4
```

The same structure works for ResNet50 and ViT-B/16; use
`--set model.pretrained=false` to avoid downloading ImageNet weights during a
local smoke test.

---

## 13. Reproducibility and tests

```bash
python -m pytest -q
ruff check camtrapro tests
```

The test suite covers config inheritance/overrides, directory and WILDS-like
metadata manifest construction, deterministic class-stratified splits, dataset
loading, all three model forward passes, backbone freezing, CNN/ViT Grad-CAM
tensor handling, and metric/confusion-artefact generation.

Reproducibility details:

- one fixed seed (42) for Python, NumPy, and PyTorch,
- deterministic cuDNN settings,
- deterministic per-worker dataloader seeding,
- deterministic, class-sorted manifest sampling,
- full resolved config and environment metadata saved next to every run,
- image-path overlap audit in `manifest_stats.json`,
- no test-time augmentation or test-set tuning.

Unexpected files are ignored by Git. Dataset images, generated manifests and
checkpoints remain local until uploaded; see [`data/README.md`](data/README.md)
and [`checkpoints/README.md`](checkpoints/README.md).

---

## 14. Notes and limitations

- The proposal's example code uses 182 classes, but the current WILDS iWildCam
  release can report a different total (its loader derives the count from the
  labels). This repository derives the class list from `categories.csv` and does
  not hard-code a number, so the actual manifest label space is always
  consistent across training, evaluation, and checkpoints.
- The default official test sets are kept intact. Only the training split is
  stratified and subsampled.
- Validation is carved out of the sampled training split. Evaluation and Grad-CAM
  require the checkpoint's class names/order to match the manifest exactly; keep
  the original manifest with the checkpoint for exact reproduction.
- The official WILDS `val` split is OOD/transmutation and is not used in the
  default pipeline. Validation is drawn from the sampled training split, which
  keeps model selection in-distribution and reserves the official ID/OOD test
  sets for final reporting.
- Efficiency measurements are hardware-dependent; report the GPU model and batch
  size alongside FPS. The script saves environment details in `efficiency.json`.
- The synthetic dataset is a code test, not an experimental result.

---

## 15. References

- Beery, Cole, and Gjoka. *The iWildCam 2020 Competition Dataset.*
- Koh et al. *WILDS: A Benchmark of in-the-Wild Distribution Shifts.*
- He et al. *Deep Residual Learning for Image Recognition.*
- Dosovitskiy et al. *An Image is Worth 16x16 Words.*
- Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization.*
