"""Model definitions and trainable-parameter utilities.

All architectures are compared under the same data pipeline and optimisation
protocol. Only the backbone, its pre-training, and the final classification head
differ between the main runs.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
from torch import nn
from torchvision import models as tv_models

LOGGER = logging.getLogger(__name__)

SUPPORTED_MODELS = ("baseline_cnn", "resnet50", "vit_b16")

# Accept descriptive aliases in configs so that the code matches the wording in
# the project slides ("feature extraction" vs. "full fine-tuning").
_FULL_MODES = {"full", "finetune", "fine_tune", "end_to_end"}
_LINEAR_MODES = {"linear", "linear_probe", "feature_extractor", "frozen"}


class ConvBNReLU(nn.Sequential):
    """Small convolutional block used by the from-scratch baseline."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class BaselineCNN(nn.Module):
    """Compact CNN trained from scratch (the low-capacity reference model).

    It has roughly one million parameters, far fewer than ResNet50 or ViT-B/16.
    The architecture is intentionally simple: four stages of 3x3 convolutions,
    global average pooling, dropout, and a linear classifier.
    """

    def __init__(self, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBNReLU(3, 32),
            nn.MaxPool2d(2),
            ConvBNReLU(32, 64),
            ConvBNReLU(64, 64),
            nn.MaxPool2d(2),
            ConvBNReLU(64, 128),
            ConvBNReLU(128, 128),
            nn.MaxPool2d(2),
            ConvBNReLU(128, 256),
            ConvBNReLU(256, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        features = self.pool(features).flatten(1)
        return self.classifier(features)


def _resolve_weights(weights_enum: Any, requested: Any) -> Any:
    """Resolve a named torchvision weight variant, defaulting to DEFAULT."""
    if requested is None or str(requested).strip() in {"", "DEFAULT", "default"}:
        return weights_enum.DEFAULT
    name = str(requested).strip()
    if not hasattr(weights_enum, name):
        options = sorted(
            value for value in dir(weights_enum) if value.isupper() and not value.startswith("_")
        )
        raise ValueError(f"Unknown torchvision weight variant {name!r}. Available: {options}")
    return getattr(weights_enum, name)


def _build_resnet50(
    num_classes: int,
    pretrained: bool,
    dropout: float,
    weights_name: Any = None,
) -> nn.Module:
    weights = _resolve_weights(tv_models.ResNet50_Weights, weights_name) if pretrained else None
    model = tv_models.resnet50(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def _build_vit_b16(
    num_classes: int,
    pretrained: bool,
    dropout: float,
    image_size: int,
    weights_name: Any = None,
) -> nn.Module:
    if pretrained and image_size != 224:
        raise ValueError(
            "ImageNet-pretrained ViT-B/16 expects 224x224 inputs because its "
            f"positional embeddings are fixed; got image_size={image_size}."
        )
    weights = _resolve_weights(tv_models.ViT_B_16_Weights, weights_name) if pretrained else None
    kwargs: dict[str, Any] = {}
    # torchvision's ViT builder accepts image_size as a keyword. Non-224 sizes
    # are useful for small smoke tests when pre-training is disabled.
    if image_size != 224:
        kwargs["image_size"] = image_size
    model = tv_models.vit_b_16(weights=weights, **kwargs)
    in_features = model.heads.head.in_features
    # Replace the 1000-way ImageNet head. The preceding dropout is part of the
    # torchvision head; supplying it explicitly keeps the head comparable to the
    # ResNet50 and baseline heads.
    model.heads = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(
    model_config: dict[str, Any],
    num_classes: int,
    image_size: int = 224,
) -> nn.Module:
    """Create one of the three models described in the project proposal."""
    if num_classes < 1:
        raise ValueError(f"num_classes must be positive, got {num_classes}")

    name = str(model_config.get("name", "")).lower()
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model {name!r}. Choose one of {SUPPORTED_MODELS}.")

    pretrained = bool(model_config.get("pretrained", False))
    dropout = float(model_config.get("dropout", 0.2))
    weights_name = model_config.get("weights")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}")

    if name == "baseline_cnn":
        model = BaselineCNN(num_classes=num_classes, dropout=dropout)
    elif name == "resnet50":
        model = _build_resnet50(num_classes, pretrained, dropout, weights_name)
    else:
        model = _build_vit_b16(num_classes, pretrained, dropout, image_size, weights_name)

    LOGGER.info(
        "Built %s (num_classes=%d, pretrained=%s, trainable params=%.2fM)",
        name,
        num_classes,
        pretrained,
        count_parameters(model)["trainable"] / 1e6,
    )
    return model


def _normalise_mode(mode: str) -> str:
    value = str(mode).lower()
    if value in _FULL_MODES:
        return "full"
    if value in _LINEAR_MODES:
        return "linear"
    raise ValueError(
        f"Unknown training mode {mode!r}. Use 'full' or 'linear' "
        "(aliases: feature_extractor, finetune, ...)."
    )


def head_module(model: nn.Module, model_name: str) -> nn.Module:
    """Return the classification head that is trained in linear-probe mode."""
    name = model_name.lower()
    if name == "baseline_cnn":
        return model.classifier
    if name == "resnet50":
        return model.fc
    if name == "vit_b16":
        return model.heads
    raise ValueError(f"Unsupported model name {model_name!r}")


def configure_trainable(
    model: nn.Module,
    model_name: str,
    mode: str = "full",
) -> dict[str, int]:
    """Freeze the backbone for linear probing, or unfreeze everything.

    Freezing gradients before constructing the optimizer is important: AdamW
    then receives only the parameters that actually need updates.
    """
    resolved = _normalise_mode(mode)
    for parameter in model.parameters():
        parameter.requires_grad = False

    if resolved == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True
    else:
        for parameter in head_module(model, model_name).parameters():
            parameter.requires_grad = True

    counts = count_parameters(model)
    LOGGER.info(
        "Training mode=%s | trainable=%d (%.2fM) | total=%d",
        resolved,
        counts["trainable"],
        counts["trainable"] / 1e6,
        counts["total"],
    )
    return counts


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count all parameters, trainable parameters, and tensor bytes."""
    total = 0
    trainable = 0
    parameter_bytes = 0
    buffer_bytes = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
        parameter_bytes += count * parameter.element_size()
    for buffer in model.buffers():
        buffer_bytes += buffer.numel() * buffer.element_size()
    return {
        "total": total,
        "trainable": trainable,
        "parameter_bytes": parameter_bytes,
        "buffer_bytes": buffer_bytes,
        "size_bytes": parameter_bytes + buffer_bytes,
    }


def set_training_mode(model: nn.Module, model_name: str, mode: str) -> None:
    """Switch train/eval submodules without disturbing frozen statistics.

    During linear probing the backbone remains in eval mode, so BatchNorm
    running statistics are not changed. The head is kept in train mode so its
    dropout (if any) remains active.
    """
    resolved = _normalise_mode(mode)
    model.train()
    if resolved == "linear":
        for module in model.modules():
            module.eval()
        head_module(model, model_name).train()


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the convolutional or token-map layer used by Grad-CAM.

    ResNet50 uses the final residual block. For ViT-B/16 the layer-norm output
    of the final transformer block provides per-token features, which Grad-CAM
    can reshape into a spatial grid.
    """
    name = model_name.lower()
    if name == "baseline_cnn":
        # Last ConvBNReLU block -> its 3x3 convolution before BN/ReLU.
        return model.features[-1][0]
    if name == "resnet50":
        return model.layer4[-1]
    if name == "vit_b16":
        return model.encoder.layers[-1].ln_1
    raise ValueError(f"Unsupported model name {model_name!r}")


def spatial_grid_from_tokens(token_count: int) -> int:
    """Return the square patch grid side implied by a ViT token sequence."""
    side = math.isqrt(token_count)
    if side * side != token_count:
        raise ValueError(f"Token sequence of length {token_count} is not a square patch grid.")
    return side
