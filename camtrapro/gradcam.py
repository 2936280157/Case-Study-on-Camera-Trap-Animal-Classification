"""Grad-CAM for both convolutional feature maps and ViT token sequences."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .datasets import denormalize


class GradCAM:
    """Compute class-discriminative heatmaps with forward/backward hooks.

    CNN targets produce 4D tensors (B, C, H, W). ViT targets produce token
    sequences (B, 1 + N, C); the class token is removed and the remaining N
    tokens are reshaped into the square patch grid.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.model.eval()
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._gradient_handle: Any = None
        self._forward_handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module: Any, _inputs: Any, output: Any) -> None:
        if isinstance(output, (tuple, list)):
            output = output[0]
        self.activations = output.detach()
        if self._gradient_handle is not None:
            self._gradient_handle.remove()
        # Registering the tensor hook here lets us capture the gradient that
        # flows backwards through the selected activation, regardless of whether
        # the layer is a conv block or a ViT layer-norm.
        self._gradient_handle = output.register_hook(self._capture_gradient)

    def _capture_gradient(self, gradient: torch.Tensor) -> None:
        self.gradients = gradient.detach()

    def _cam_from_tensor(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
    ) -> torch.Tensor:
        return cam_from_activations(activations, gradients)

    def generate(
        self,
        inputs: torch.Tensor,
        target_class: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Return a (B, H, W) heatmap normalised to [0, 1] for each input."""
        if inputs.ndim != 4:
            raise ValueError(f"Expected BCHW input, got shape {tuple(inputs.shape)}")
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        logits = self.model(inputs)
        if target_class is None:
            targets = logits.argmax(dim=1)
        elif isinstance(target_class, int):
            targets = torch.full(
                (inputs.shape[0],),
                target_class,
                dtype=torch.long,
                device=logits.device,
            )
        else:
            targets = target_class.to(device=logits.device, dtype=torch.long)
            if targets.ndim == 0:
                targets = targets.expand(inputs.shape[0])
            if targets.shape[0] != inputs.shape[0]:
                raise ValueError("target_class batch size does not match inputs.")

        score = logits.gather(1, targets.reshape(-1, 1)).sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM hooks did not capture activations. Check the target layer."
            )

        cam = self._cam_from_tensor(self.activations, self.gradients)
        cam = F.relu(cam)
        # Normalise each sample independently; do not let one image's scale
        # change the intensity of another image in the batch.
        maximum = cam.flatten(1).max(dim=1).values.view(-1, 1, 1)
        cam = cam / maximum.clamp_min(1e-8)
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=inputs.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        return cam.detach()

    def remove(self) -> None:
        """Release all hooks; safe to call more than once."""
        if self._forward_handle is not None:
            self._forward_handle.remove()
            self._forward_handle = None
        if self._gradient_handle is not None:
            self._gradient_handle.remove()
            self._gradient_handle = None


def _is_square(value: int) -> bool:
    root = math.isqrt(value)
    return root * root == value


def cam_from_activations(
    activations: torch.Tensor,
    gradients: torch.Tensor,
) -> torch.Tensor:
    """Reduce activations and gradients to a (B, H, W) CAM.

    CNN activations are (B, C, H, W). ViT activations are (B, tokens, C), with
    an optional class token followed by a square grid of patch tokens.
    """
    if activations.ndim == 4:
        if activations.shape != gradients.shape:
            raise ValueError("Activation and gradient shapes differ.")
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        return (weights * activations).sum(dim=1)

    if activations.ndim == 3:
        token_count = int(activations.shape[1])
        if token_count > 1 and _is_square(token_count - 1):
            start = 1
            side = int(math.isqrt(token_count - 1))
        elif token_count >= 1 and _is_square(token_count):
            start = 0
            side = int(math.isqrt(token_count))
        else:
            raise ValueError(
                "ViT activations must be a square patch grid, optionally "
                f"prefixed by a class token; got {token_count} tokens."
            )
        tokens = activations[:, start:, :]
        token_gradients = gradients[:, start:, :]
        token_weights = token_gradients.mean(dim=1, keepdim=True)
        cam = (token_weights * tokens).sum(dim=-1)
        return cam.reshape(activations.shape[0], side, side)

    raise ValueError(
        "Grad-CAM target must produce 4D feature maps or 3D ViT tokens; "
        f"got shape {tuple(activations.shape)}."
    )


def cam_to_heatmap(cam: torch.Tensor, colormap: str = "jet") -> np.ndarray:
    """Convert a [0, 1] CAM to an RGB heatmap array."""
    from matplotlib import colormaps

    cam_np = cam.detach().cpu().numpy()
    cam_np = np.clip(cam_np, 0.0, 1.0)
    return colormaps[colormap](cam_np)[..., :3]


def overlay_cam(
    image: torch.Tensor,
    cam: torch.Tensor,
    mean: list[float],
    std: list[float],
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Overlay a Grad-CAM heatmap on a normalised CHW image tensor."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1].")
    base = denormalize(image.detach(), mean, std).permute(1, 2, 0).cpu().numpy()
    heatmap = cam_to_heatmap(cam, colormap=colormap)
    overlay = (1.0 - alpha) * base + alpha * heatmap
    return np.clip(overlay, 0.0, 1.0)
