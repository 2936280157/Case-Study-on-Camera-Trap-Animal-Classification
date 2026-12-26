"""Evaluate trained checkpoints on ID and OOD splits."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from .config import load_config, resolve_project_path
from .datasets import manifest_from_config, make_loader_for_split, split_summary
from .engine import (
    amp_is_enabled,
    load_trained_model,
    metrics_after_inference,
    run_inference,
    save_predictions_csv,
)
from .metrics import (
    confusion_matrix_array,
    generalization_gap,
    save_confusion_matrix,
    top_confusions,
)
from .utils import (
    add_common_arguments,
    configure_logging,
    environment_info,
    resolve_device,
    seed_everything,
    write_json,
)

LOGGER = logging.getLogger(__name__)


def _default_checkpoint(config: dict[str, Any]) -> Path:
    output_root = resolve_project_path(config["paths"]["output_root"])
    return output_root / str(config["run_name"]) / "checkpoint_best.pt"


def _split_list(config: dict[str, Any], requested: str) -> list[str]:
    if requested == "all":
        return [str(split) for split in config["eval"].get("splits", ["id_test", "ood_test"])]
    return [requested]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate ID/OOD robustness.")
    add_common_arguments(parser)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint path; defaults to outputs/<run_name>/checkpoint_best.pt.",
    )
    parser.add_argument(
        "--split",
        default="all",
        choices=("all", "val", "id_test", "ood_test"),
        help="Which split to evaluate (default: all configured eval splits).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where metrics and figures are written; defaults to the run's evaluation folder.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config, args.overrides)
    run_name = str(config["run_name"])
    output_root = resolve_project_path(config["paths"]["output_root"])
    output_dir = Path(args.output_dir) if args.output_dir else output_root / run_name / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(
        config.get("logging", {}).get("level", "INFO"),
        log_file=output_dir / "evaluate.log",
    )

    seed_everything(int(config.get("seed", 42)), deterministic=True)
    device = resolve_device(args.device or config.get("device", "auto"))
    manifest, image_root = manifest_from_config(config)
    classes = list(manifest["classes"])
    LOGGER.info("Manifest splits: %s | classes: %d", split_summary(manifest), len(classes))

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else _default_checkpoint(config)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    LOGGER.info("Checkpoint: %s", checkpoint_path)
    model, checkpoint = load_trained_model(config, checkpoint_path, manifest, device)

    split_names = _split_list(config, args.split)
    for split_name in split_names:
        if split_name not in manifest["splits"]:
            raise KeyError(
                f"Split {split_name!r} is not in the manifest. "
                f"Available: {sorted(manifest['splits'])}"
            )
        if not manifest["splits"][split_name]:
            raise ValueError(f"Split {split_name!r} is empty.")

    amp_enabled = amp_is_enabled(device, bool(config["eval"].get("amp", False)))
    split_results: dict[str, Any] = {}
    summary_splits: dict[str, Any] = {}

    for split_name in split_names:
        _, loader = make_loader_for_split(
            config,
            manifest,
            image_root,
            split=split_name,
            train=False,
            batch_size=int(config["eval"]["batch_size"]),
            num_workers=int(config["data"]["num_workers"]),
            seed=int(config.get("seed", 42)),
        )
        LOGGER.info("Evaluating %s (%d images)...", split_name, len(manifest["splits"][split_name]))
        inference = run_inference(model, loader, device, amp_enabled=amp_enabled)
        metrics = metrics_after_inference(inference, len(classes), classes)

        matrix = confusion_matrix_array(inference["y_true"], inference["y_pred"], len(classes))
        artifacts: dict[str, Any] = {}
        if bool(config["eval"].get("confusion_matrix", True)):
            artifacts = save_confusion_matrix(matrix, classes, output_dir, split_name)
            artifacts["top_confusions"] = top_confusions(
                matrix,
                classes,
                top_k=int(config["eval"].get("top_confusions", 20)),
            )
        if bool(config["eval"].get("save_predictions", True)):
            prediction_path = output_dir / f"predictions_{split_name}.csv"
            save_predictions_csv(inference, manifest, split_name, prediction_path)
            artifacts["predictions_csv"] = str(prediction_path)

        result = {
            "split": split_name,
            "metrics": metrics,
            "inference_time_sec": inference["inference_time_sec"],
            "images_per_second": float(
                metrics["num_samples"] / max(inference["inference_time_sec"], 1e-9)
            ),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_model": checkpoint.get("model_name"),
            "artifacts": artifacts,
        }
        split_results[split_name] = result
        summary_splits[split_name] = {
            "num_samples": metrics["num_samples"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "inference_time_sec": inference["inference_time_sec"],
        }
        write_json(output_dir / f"metrics_{split_name}.json", result)
        LOGGER.info(
            "%s | n=%d | accuracy %.4f | macro-F1 %.4f | balanced acc %.4f",
            split_name,
            metrics["num_samples"],
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["balanced_accuracy"],
        )

    gap = None
    if "id_test" in split_results and "ood_test" in split_results:
        gap = generalization_gap(
            split_results["id_test"]["metrics"],
            split_results["ood_test"]["metrics"],
        )
        LOGGER.info(
            "Generalization gap | acc %.4f | macro-F1 %.4f",
            gap["accuracy"],
            gap["macro_f1"],
        )

    summary = {
        "run_name": run_name,
        "model": config["model"]["name"],
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "classes": classes,
        "split_metrics": summary_splits,
        "generalization_gap": gap,
        "environment": environment_info(),
        "configuration": config,
    }
    write_json(output_dir / "summary.json", summary)
    LOGGER.info("Evaluation summary written to %s", output_dir / "summary.json")


if __name__ == "__main__":
    main()
