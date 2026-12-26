"""Training and inference loops shared by all architectures."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import compute_metrics
from .models import build_model, set_training_mode

LOGGER = logging.getLogger(__name__)


def amp_is_enabled(device: torch.device, configured: bool) -> bool:
    """AMP is only used on CUDA; CPU/MPS runs stay in float32."""
    return bool(configured) and device.type == "cuda"


def make_grad_scaler(enabled: bool) -> Any:
    """Create an AMP scaler while remaining compatible with older torch APIs."""
    if not enabled:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=True)


def create_optimizer(model: nn.Module, train_config: dict[str, Any]) -> torch.optim.Optimizer:
    """Create the optimizer from the shared config, using trainable parameters only."""
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("No trainable parameters: check train.mode and the model head.")
    name = str(train_config.get("optimizer", "adamw")).lower()
    learning_rate = float(train_config["lr"])
    weight_decay = float(train_config.get("weight_decay", 0.0))
    if learning_rate <= 0:
        raise ValueError("train.lr must be positive.")

    if name == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    if name == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=learning_rate,
            momentum=float(train_config.get("momentum", 0.9)),
            weight_decay=weight_decay,
        )
    raise ValueError(f"Unsupported optimizer {name!r}; use 'adamw' or 'sgd'.")


class ManualLRScheduler:
    """Small per-step warm-up + cosine schedule with no AMP-specific state.

    PyTorch's LambdaLR tracks whether ``optimizer.step()`` has been called and
    emits a warning if a GradScaler skips the first step because of inf/nan.
    This lightweight policy makes the same update explicit and is easier to
    reason about for a controlled experiment.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: int,
        name: str = "cosine",
    ) -> None:
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.name = name
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.last_step = 0
        self._set_lr(0)

    def factor(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / self.warmup_steps
        if step >= self.total_steps:
            return 0.0
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    def _set_lr(self, step: int) -> None:
        factor = max(0.0, min(1.0, self.factor(step)))
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor

    def step(self) -> None:
        self.last_step += 1
        self._set_lr(self.last_step)


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    train_config: dict[str, Any],
    steps_per_epoch: int,
) -> ManualLRScheduler | None:
    """Create per-step warm-up + cosine decay, or no scheduler."""
    scheduler_name = str(train_config.get("scheduler", "none")).lower()
    if scheduler_name in {"none", "constant", "null"}:
        return None
    if scheduler_name not in {"cosine", "cosine_decay"}:
        raise ValueError(f"Unsupported scheduler {scheduler_name!r}; use 'cosine' or 'none'.")
    if steps_per_epoch < 1:
        raise ValueError("steps_per_epoch must be positive.")

    epochs = int(train_config["epochs"])
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(
        total_steps,
        max(0, int(float(train_config.get("warmup_epochs", 0.0)) * steps_per_epoch)),
    )
    return ManualLRScheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        name=scheduler_name,
    )


def train_one_epoch(
    model: nn.Module,
    model_name: str,
    mode: str,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scheduler: Any,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    amp_enabled: bool,
    grad_clip_norm: float | None,
    epoch: int,
    log_interval: int = 20,
) -> tuple[float, float]:
    """Run one training epoch and return average loss and accuracy."""
    set_training_mode(model, model_name, mode)

    running_loss = 0.0
    correct = 0
    seen = 0
    progress = tqdm(loader, desc=f"train epoch {epoch}", leave=False)

    for step, (images, labels, _indices) in enumerate(progress, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # PyTorch exposes this counter internally; it lets us avoid advancing a
        # per-step scheduler when GradScaler skips a step because of inf/nan.
        step_count_before = getattr(optimizer, "_step_count", None)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    float(grad_clip_norm),
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm:
                nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    float(grad_clip_norm),
                )
            optimizer.step()

        if scheduler is not None:
            step_count_after = getattr(optimizer, "_step_count", None)
            if (
                step_count_before is None
                or step_count_after is None
                or step_count_after > step_count_before
            ):
                scheduler.step()

        batch_size = labels.size(0)
        running_loss += float(loss.detach()) * batch_size
        seen += batch_size
        correct += int((logits.detach().argmax(dim=1) == labels).sum().item())

        if log_interval and step % log_interval == 0:
            progress.set_postfix(
                loss=f"{running_loss / max(1, seen):.4f}",
                acc=f"{correct / max(1, seen):.3f}",
            )

    if seen == 0:
        raise ValueError("Training loader produced no batches.")
    return running_loss / seen, correct / seen


@torch.inference_mode()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool = False,
) -> dict[str, Any]:
    """Run deterministic inference and return labels, predictions, and confidences."""
    model.eval()
    truths: list[int] = []
    predictions: list[int] = []
    confidences: list[float] = []
    indices: list[int] = []

    started = time.perf_counter()
    progress = tqdm(loader, desc="evaluate", leave=False)
    for images, labels, batch_indices in progress:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
        probabilities = torch.softmax(logits.float(), dim=1)
        confidence, prediction = probabilities.max(dim=1)
        truths.extend(int(value) for value in labels.tolist())
        predictions.extend(int(value) for value in prediction.tolist())
        confidences.extend(float(value) for value in confidence.tolist())
        indices.extend(int(value) for value in batch_indices.tolist())

    elapsed = time.perf_counter() - started
    return {
        "y_true": np.asarray(truths, dtype=np.int64),
        "y_pred": np.asarray(predictions, dtype=np.int64),
        "confidence": np.asarray(confidences, dtype=np.float64),
        "indices": np.asarray(indices, dtype=np.int64),
        "inference_time_sec": float(elapsed),
    }


def build_model_from_config(
    config: dict[str, Any],
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    model = build_model(
        config["model"],
        num_classes=num_classes,
        image_size=int(config["data"]["image_size"]),
    )
    return model.to(device)


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint on CPU-compatible storage with PyTorch 2.6 safety."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Train first or pass --checkpoint.")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch versions do not expose weights_only
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint must be a dictionary, got {type(checkpoint)}.")
    return checkpoint


def state_dict_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    state = checkpoint.get("model_state_dict") or checkpoint.get("state_dict")
    if state is None:
        raise KeyError("Checkpoint has no 'model_state_dict' or 'state_dict' entry.")
    # Support checkpoints saved through DataParallel.
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    return state


def load_trained_model(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    manifest: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate the configured architecture and load trained weights."""
    checkpoint = read_checkpoint(checkpoint_path)
    classes = checkpoint.get("classes", manifest["classes"])
    if len(classes) != len(manifest["classes"]):
        raise ValueError(
            "Checkpoint class count does not match the manifest: "
            f"{len(classes)} vs. {len(manifest['classes'])}."
        )
    if list(classes) != list(manifest["classes"]):
        raise ValueError(
            "Checkpoint class names/order differ from the current manifest. "
            "Use the manifest that was used to train the checkpoint; label order "
            "must match for accuracy and Grad-CAM to be meaningful."
        )

    checkpoint_model_name = checkpoint.get("model_name")
    configured_model_name = str(config["model"]["name"])
    if checkpoint_model_name and str(checkpoint_model_name) != configured_model_name:
        raise ValueError(
            f"Checkpoint was trained as {checkpoint_model_name!r}, but config "
            f"requests {configured_model_name!r}."
        )

    model = build_model_from_config(config, len(classes), device)
    state = state_dict_from_checkpoint(checkpoint)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "The checkpoint does not match the configured architecture. "
            "Use the same model config that produced the checkpoint."
        ) from exc
    model.eval()
    return model, checkpoint


def metrics_after_inference(
    inference: dict[str, Any],
    num_classes: int,
    class_names: list[str],
) -> dict[str, Any]:
    return compute_metrics(
        inference["y_true"],
        inference["y_pred"],
        num_classes=num_classes,
        class_names=class_names,
    )


def save_predictions_csv(
    inference: dict[str, Any],
    manifest: dict[str, Any],
    split: str,
    output_path: str | Path,
) -> None:
    """Write per-image predictions for error galleries and later analysis."""
    import pandas as pd

    classes = manifest["classes"]
    records = manifest["splits"][split]
    if len(inference["indices"]) != len(records):
        LOGGER.warning(
            "Prediction count %d differs from split size %d for %s.",
            len(inference["indices"]),
            len(records),
            split,
        )
    rows = []
    for index, truth, prediction, confidence in zip(
        inference["indices"],
        inference["y_true"],
        inference["y_pred"],
        inference["confidence"],
    ):
        record = records[int(index)]
        rows.append(
            {
                "index": int(index),
                "path": record["path"],
                "domain": record.get("domain", ""),
                "label": int(truth),
                "label_name": classes[int(truth)],
                "prediction": int(prediction),
                "prediction_name": classes[int(prediction)],
                "confidence": float(confidence),
                "correct": bool(int(truth) == int(prediction)),
            }
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
