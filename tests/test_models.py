from __future__ import annotations

import pytest
import torch

from camtrapro.models import (
    build_model,
    configure_trainable,
    count_parameters,
    get_gradcam_target_layer,
)


@pytest.mark.parametrize("model_name", ["baseline_cnn", "resnet50", "vit_b16"])
def test_models_produce_logits_for_three_classes(model_name: str) -> None:
    torch.manual_seed(0)
    model = build_model(
        {"name": model_name, "pretrained": False, "dropout": 0.2},
        num_classes=3,
        image_size=224,
    )
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224))
    assert output.shape == (2, 3)
    assert torch.isfinite(output).all()
    target = get_gradcam_target_layer(model, model_name)
    assert target is not None


@pytest.mark.parametrize("model_name", ["resnet50", "vit_b16"])
def test_linear_probe_freezes_the_backbone(model_name: str) -> None:
    model = build_model(
        {"name": model_name, "pretrained": False, "dropout": 0.2},
        num_classes=4,
        image_size=224,
    )
    before = count_parameters(model)
    counts = configure_trainable(model, model_name, "linear")
    assert counts["trainable"] < before["total"] * 0.05
    assert counts["trainable"] > 0
    frozen = [parameter for parameter in model.parameters() if not parameter.requires_grad]
    assert frozen, "At least the backbone must be frozen during linear probing."


def test_full_finetuning_unfreezes_everything() -> None:
    model = build_model(
        {"name": "resnet50", "pretrained": False, "dropout": 0.2},
        num_classes=4,
        image_size=224,
    )
    counts = configure_trainable(model, "resnet50", "full")
    assert counts["trainable"] == counts["total"]


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_model({"name": "not_a_model"}, num_classes=2)
