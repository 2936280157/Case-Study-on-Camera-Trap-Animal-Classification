"""Build an annotated gallery of misclassified (or selected) samples."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import (
    default_evaluation_dir,
    ensure_predictions,
    load_split_dataset,
    predictions_are_valid,
    read_predictions,
    select_prediction_rows,
)
from .config import load_config, resolve_project_path
from .datasets import denormalize, manifest_from_config
from .engine import load_trained_model
from .utils import (
    add_common_arguments,
    configure_logging,
    resolve_device,
    seed_everything,
    write_json,
)

LOGGER = logging.getLogger(__name__)


def _default_checkpoint(config: dict[str, Any]) -> Path:
    return (
        resolve_project_path(config["paths"]["output_root"])
        / str(config["run_name"])
        / "checkpoint_best.pt"
    )


def _save_gallery(
    items: list[dict[str, Any]],
    split: str,
    selection: str,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not items:
        return
    columns = min(4, len(items))
    rows = math.ceil(len(items) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.0 * columns, 4.35 * rows))
    axes_array = np.atleast_1d(axes).ravel()
    for axis in axes_array:
        axis.axis("off")

    for axis, item in zip(axes_array, items):
        axis.imshow(item["image"])
        axis.set_title(
            f"True: {item['true_name']}\nPred: {item['pred_name']} ({item['confidence']:.2f})",
            fontsize=8,
        )
    figure.suptitle(
        f"Error gallery - {split} - selection={selection}"
        if selection == "errors"
        else f"{selection.title()} samples - {split}",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create an OOD error gallery.")
    add_common_arguments(parser)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--split",
        default="ood_test",
        choices=("val", "id_test", "ood_test"),
    )
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument(
        "--selection",
        default="errors",
        choices=("errors", "correct", "random"),
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--force-predictions", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.overrides)
    run_name = str(config["run_name"])
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else resolve_project_path(config["paths"]["output_root"]) / run_name / "errors"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(
        config.get("logging", {}).get("level", "INFO"),
        log_file=output_dir / "error_gallery.log",
    )

    seed = int(config.get("seed", 42))
    seed_everything(seed, deterministic=True)
    device = resolve_device(args.device or config.get("device", "auto"))
    manifest, image_root = manifest_from_config(config)
    classes = list(manifest["classes"])

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else _default_checkpoint(config)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    model, _ = load_trained_model(config, checkpoint_path, manifest, device)

    num_samples = int(
        args.num_samples
        if args.num_samples is not None
        else config["explain"].get("num_samples", 12)
    )
    eval_dir = default_evaluation_dir(config)
    if args.predictions:
        prediction_path = Path(args.predictions)
        if not prediction_path.is_absolute():
            prediction_path = Path.cwd() / prediction_path
        predictions = read_predictions(prediction_path)
        if not predictions_are_valid(predictions, len(manifest["splits"][args.split])):
            raise ValueError("The supplied prediction CSV does not match this split.")
        source = str(prediction_path)
    else:
        predictions = ensure_predictions(
            config,
            manifest,
            image_root,
            args.split,
            model,
            device,
            eval_dir,
            force=args.force_predictions,
        )
        source = str(eval_dir / f"predictions_{args.split}.csv")

    selected = select_prediction_rows(predictions, args.selection, num_samples, seed)
    if selected.empty:
        LOGGER.warning("No samples matched selection=%s for split=%s.", args.selection, args.split)
        return

    dataset = load_split_dataset(config, manifest, image_root, args.split)
    mean = config["data"]["normalize"]["mean"]
    std = config["data"]["normalize"]["std"]
    items: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        index = int(row["index"])
        image, label, returned_index = dataset[index]
        if returned_index != index:
            raise RuntimeError("Dataset index mismatch while building gallery.")
        true_label = int(label)
        predicted_label = int(row["prediction"])
        true_name = classes[true_label]
        pred_name = classes[predicted_label]
        confidence = float(row["confidence"])
        items.append(
            {
                "image": denormalize(image, mean, std).permute(1, 2, 0).cpu().numpy(),
                "true_name": true_name,
                "pred_name": pred_name,
                "confidence": confidence,
            }
        )
        records.append(
            {
                "index": index,
                "path": dataset.path_for_index(index),
                "true_label": true_label,
                "true_name": true_name,
                "predicted_label": predicted_label,
                "predicted_name": pred_name,
                "confidence": confidence,
                "correct": bool(true_label == predicted_label),
            }
        )

    gallery_path = output_dir / f"error_gallery_{args.split}.png"
    _save_gallery(items, args.split, args.selection, gallery_path)
    write_json(
        output_dir / f"error_gallery_{args.split}.json",
        {
            "split": args.split,
            "selection": args.selection,
            "num_selected": len(items),
            "seed": seed,
            "predictions": source,
            "samples": records,
        },
    )
    LOGGER.info("Saved gallery to %s", gallery_path)


if __name__ == "__main__":
    main()
