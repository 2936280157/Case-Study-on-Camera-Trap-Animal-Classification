"""Train one controlled architecture on the prepared manifest."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import load_config, resolve_project_path, save_config
from .datasets import (
    manifest_from_config,
    make_loader_for_split,
    split_summary,
)
from .engine import (
    amp_is_enabled,
    build_model_from_config,
    create_optimizer,
    create_scheduler,
    make_grad_scaler,
    metrics_after_inference,
    run_inference,
    train_one_epoch,
)
from .models import configure_trainable, count_parameters
from .utils import (
    add_common_arguments,
    configure_logging,
    environment_info,
    resolve_device,
    seed_everything,
    write_json,
)

LOGGER = logging.getLogger(__name__)


def _select_metric(metrics: dict[str, Any], monitor: str) -> float:
    if monitor not in {"accuracy", "macro_f1"}:
        raise ValueError(f"Unsupported train.monitor={monitor!r}; choose 'accuracy' or 'macro_f1'.")
    return float(metrics[monitor])


def _checkpoint_payload(
    model: nn.Module,
    config: dict[str, Any],
    classes: list[str],
    epoch: int,
    val_metrics: dict[str, Any],
    best_score: float,
) -> dict[str, Any]:
    """Minimal inference checkpoint: weights, label space, and provenance.

    Optimizer state is intentionally omitted to keep downloadable checkpoints
    small. Experiments can still be exactly restarted by rerunning the config.
    """
    return {
        "epoch": int(epoch),
        "model_name": str(config["model"]["name"]),
        "model_state_dict": model.state_dict(),
        "classes": list(classes),
        "val_metrics": val_metrics,
        "best_score": float(best_score),
        "monitor": str(config["train"]["monitor"]),
        "config": config,
        "torch_version": torch.__version__,
    }


def _save_checkpoint(
    payload: dict[str, Any],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a camera-trap robustness model.")
    add_common_arguments(parser)
    args = parser.parse_args(argv)

    config = load_config(args.config, args.overrides)
    run_name = config.get("run_name")
    if not run_name:
        raise ValueError("Config needs a non-empty `run_name`.")
    if any(separator in str(run_name) for separator in ("/", "\\")):
        raise ValueError(f"run_name must not contain path separators: {run_name!r}")

    output_root = resolve_project_path(config["paths"]["output_root"])
    output_dir = output_root / str(run_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(
        config.get("logging", {}).get("level", "INFO"),
        log_file=output_dir / "train.log",
    )

    seed = int(config.get("seed", 42))
    seed_everything(seed, deterministic=True)
    device = resolve_device(args.device or config.get("device", "auto"))
    LOGGER.info("Run: %s | config: %s", run_name, args.config)
    LOGGER.info("Device: %s | seed: %d", device, seed)

    manifest, image_root = manifest_from_config(config)
    classes = list(manifest["classes"])
    split_counts = split_summary(manifest)
    LOGGER.info("Manifest splits: %s | classes: %d", split_counts, len(classes))
    if "train" not in manifest["splits"] or "val" not in manifest["splits"]:
        raise ValueError("Manifest needs both `train` and `val` splits.")
    if not manifest["splits"]["val"]:
        raise ValueError(
            "The validation split is empty. Increase per-class training samples "
            "or sampling.val_fraction in the data config."
        )

    train_config = config["train"]
    model_name = str(config["model"]["name"])
    model = build_model_from_config(config, len(classes), device)
    configure_trainable(model, model_name, str(train_config.get("mode", "full")))

    train_dataset, train_loader = make_loader_for_split(
        config,
        manifest,
        image_root,
        split="train",
        train=True,
        batch_size=int(train_config["batch_size"]),
        num_workers=int(config["data"]["num_workers"]),
        seed=seed,
    )
    val_dataset, val_loader = make_loader_for_split(
        config,
        manifest,
        image_root,
        split="val",
        train=False,
        batch_size=int(config["eval"]["batch_size"]),
        num_workers=int(config["data"]["num_workers"]),
        seed=seed,
    )
    del train_dataset, val_dataset
    LOGGER.info(
        "Train batches: %d | val batches: %d",
        len(train_loader),
        len(val_loader),
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=float(train_config.get("label_smoothing", 0.0)))
    optimizer = create_optimizer(model, train_config)
    scheduler = create_scheduler(
        optimizer,
        train_config,
        steps_per_epoch=len(train_loader),
    )
    amp_enabled = amp_is_enabled(device, bool(train_config.get("amp", False)))
    scaler = make_grad_scaler(amp_enabled)
    monitor = str(train_config.get("monitor", "macro_f1"))

    save_config(config, output_dir / "config.yaml")
    write_json(output_dir / "environment.json", environment_info())
    write_json(output_dir / "split_counts.json", split_counts)
    counts = count_parameters(model)
    write_json(output_dir / "parameters.json", counts)

    history: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_epoch = 0
    best_val_metrics: dict[str, Any] | None = None
    epochs = int(train_config["epochs"])
    if epochs < 1:
        raise ValueError("train.epochs must be at least 1.")

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_accuracy = train_one_epoch(
            model,
            model_name,
            str(train_config.get("mode", "full")),
            train_loader,
            optimizer,
            criterion,
            scheduler,
            scaler,
            device,
            amp_enabled,
            float(train_config.get("grad_clip_norm") or 0.0),
            epoch,
            int(train_config.get("log_interval", 20)),
        )
        val_inference = run_inference(model, val_loader, device, amp_enabled=amp_enabled)
        val_metrics = metrics_after_inference(val_inference, len(classes), classes)
        score = _select_metric(val_metrics, monitor)
        elapsed = time.perf_counter() - epoch_start

        entry = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_accuracy),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "monitor": monitor,
            "monitor_value": score,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_sec": float(elapsed),
        }
        history.append(entry)
        LOGGER.info(
            "Epoch %d/%d | loss %.4f | train acc %.4f | val acc %.4f | val macro-F1 %.4f | %.1fs",
            epoch,
            epochs,
            train_loss,
            train_accuracy,
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
            elapsed,
        )

        # Save "last" before best so that an interrupted run still has weights.
        if bool(train_config.get("save_last", True)):
            _save_checkpoint(
                _checkpoint_payload(model, config, classes, epoch, val_metrics, best_score),
                output_dir / "checkpoint_last.pt",
            )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_metrics
            _save_checkpoint(
                _checkpoint_payload(model, config, classes, epoch, val_metrics, best_score),
                output_dir / "checkpoint_best.pt",
            )
            LOGGER.info("New best %s=%.6f at epoch %d", monitor, best_score, epoch)

        write_json(output_dir / "history.json", history)

    if best_val_metrics is None:
        raise RuntimeError("Training finished without selecting a best checkpoint.")
    summary = {
        "run_name": run_name,
        "model": model_name,
        "mode": train_config.get("mode", "full"),
        "epochs": epochs,
        "monitor": monitor,
        "best_epoch": best_epoch,
        "best_monitor_score": best_score,
        "best_val_metrics": best_val_metrics,
        "best_checkpoint": str(output_dir / "checkpoint_best.pt"),
        "last_checkpoint": str(output_dir / "checkpoint_last.pt")
        if bool(train_config.get("save_last", True))
        else None,
        "split_counts": split_counts,
        "parameters": counts,
        "history": history,
    }
    write_json(output_dir / "training_summary.json", summary)

    LOGGER.info(
        "Training complete. Best %s=%.6f at epoch %d.",
        monitor,
        best_score,
        best_epoch,
    )
    LOGGER.info("Best checkpoint: %s", output_dir / "checkpoint_best.pt")


if __name__ == "__main__":
    main()
