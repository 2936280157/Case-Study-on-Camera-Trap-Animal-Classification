from __future__ import annotations

import torch

from camtrapro.gradcam import GradCAM, cam_from_activations
from camtrapro.models import BaselineCNN, get_gradcam_target_layer


def test_cam_from_activations_supports_cnn_and_vit_shapes() -> None:
    cnn_activations = torch.randn(2, 8, 7, 7)
    cnn_gradients = torch.randn(2, 8, 7, 7)
    cnn_cam = cam_from_activations(cnn_activations, cnn_gradients)
    assert cnn_cam.shape == (2, 7, 7)

    # 196 patch tokens plus one class token, 14x14 patch grid.
    tokens = torch.randn(2, 197, 16)
    gradients = torch.randn(2, 197, 16)
    vit_cam = cam_from_activations(tokens, gradients)
    assert vit_cam.shape == (2, 14, 14)


def test_gradcam_hooks_and_normalisation_on_baseline() -> None:
    torch.manual_seed(1)
    model = BaselineCNN(num_classes=3, dropout=0.0)
    model.eval()
    gradcam = GradCAM(model, get_gradcam_target_layer(model, "baseline_cnn"))
    try:
        inputs = torch.randn(1, 3, 64, 64)
        cam = gradcam.generate(inputs, target_class=1)
    finally:
        gradcam.remove()
    assert cam.shape == (1, 64, 64)
    assert torch.isfinite(cam).all()
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0 + 1e-6
