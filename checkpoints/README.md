# Checkpoints

Fine-tuned checkpoints are not committed to regular Git because they are large
(ResNet50 is roughly 94 MB; ViT-B/16 is roughly 343 MB). Upload the files from
`outputs/<run_name>/checkpoint_best.pt` to GitHub Releases (or another stable
link) and record the URLs in the project README and the final report.

Expected files after running the three main training commands:

```text
checkpoints/baseline_cnn_best.pt
checkpoints/resnet50_best.pt
checkpoints/vit_b16_best.pt
```

The checkpoint contains the model weights, class names, the resolved config,
and validation metrics. It is enough for evaluation and Grad-CAM:

```bash
python -m camtrapro.evaluate \
  --config configs/resnet50.yaml \
  --checkpoint checkpoints/resnet50_best.pt \
  --split all

python -m camtrapro.explain \
  --config configs/resnet50.yaml \
  --checkpoint checkpoints/resnet50_best.pt \
  --split ood_test \
  --selection errors
```

If you use Git LFS instead of Releases, enable it before adding `*.pt` files:

```bash
git lfs install
git lfs track "checkpoints/*.pt"
git add .gitattributes
git add -f checkpoints/*.pt
```

Do not change the checkpoint's class order. The evaluation script validates the
number of classes, and Grad-CAM uses the checkpoint's trained head.
