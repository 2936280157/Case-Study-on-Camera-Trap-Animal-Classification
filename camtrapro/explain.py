"""Generate Grad-CAM overlays for selected ID/OOD samples."""

from __future__ import annotations

import argparse
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
from .gradcam import GradCAM, overlay_cam
from .models import get_gradcam_target_layer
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


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:60] or "class"


def _save_pair(
    base: np.ndarray,
    overlay: np.ndarray,
    true_name: str,
    pred_name: str,
    confidence: float,
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(8.2, 4.1))
    axes[0].imshow(base)
    axes[0].set_title("Model input")
    axes[1].imshow(overlay)
    axes[1].set_title(f"Grad-CAM: predicted {pred_name} ({confidence:.2f})")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(f"True: {true_name} | Predicted: {pred_name}")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _save_grid(
    cards: list[dict[str, Any]],
    split: str,
    selection: str,
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not cards:
        return
    columns = min(4, len(cards))
    rows = math.ceil(len(cards) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.0 * columns, 4.2 * rows))
    axes_array = np.atleast_1d(axes).ravel()
    for axis in axes_array:
        axis.axis("off")

    for axis, card in zip(axes_array, cards):
        axis.imshow(card["overlay"])
        axis.set_title(
            f"True: {card['true_name']}\nPred: {card['pred_name']} ({card['confidence']:.2f})",
            fontsize=8,
        )
    figure.suptitle(
        f"Grad-CAM - {split} - selection={selection} (predicted classes)",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Visualise Grad-CAM explanations.")
    add_common_arguments(parser)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--split",
        default="ood_test",
        choices=("val", "id_test", "ood_test"),
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of images; defaults to explain.num_samples.",
    )
    parser.add_argument(
        "--selection",
        default=None,
        choices=("errors", "correct", "random"),
        help="Sample selection strategy; defaults to explain.selection.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--predictions",
        default=None,
        help="Optional precomputed prediction CSV; otherwise use/run evaluation predictions.",
    )
    parser.add_argument(
        "--force-predictions",
        action="store_true",
        help="Recompute cached predictions even if a valid CSV exists.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config, args.overrides)
    run_name = str(config["run_name"])
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else resolve_project_path(config["paths"]["output_root"]) / run_name / "explain"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(
        config.get("logging", {}).get("level", "INFO"),
        log_file=output_dir / "explain.log",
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
    selection = str(args.selection or config["explain"].get("selection", "errors"))
    alpha = float(config["explain"].get("alpha", 0.45))
    colormap = str(config["explain"].get("colormap", "jet"))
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

    selected = select_prediction_rows(predictions, selection, num_samples, seed)
    if selected.empty:
        LOGGER.warning("No samples matched selection=%s for split=%s.", selection, args.split)
        write_json(
            output_dir / f"gradcam_selection_{args.split}.json",
            {
                "split": args.split,
                "selection": selection,
                "num_selected": 0,
                "predictions": source,
            },
        )
        return

    dataset = load_split_dataset(config, manifest, image_root, args.split)
    mean = config["data"]["normalize"]["mean"]
    std = config["data"]["normalize"]["std"]
    gradcam = GradCAM(model, get_gradcam_target_layer(model, str(config["model"]["name"])))

    cards: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    try:
        for _, row in selected.iterrows():
            index = int(row["index"])
            image, label, returned_index = dataset[index]
            if returned_index != index:
                raise RuntimeError("Dataset index mismatch while generating explanations.")
            true_label = int(label)
            predicted_label = int(row["prediction"])
            confidence = float(row["confidence"])
            true_name = classes[true_label]
            pred_name = classes[predicted_label]

            inputs = image.unsqueeze(0).to(device)
            target = torch.tensor([predicted_label], dtype=torch.long, device=device)
            heatmap = gradcam.generate(inputs, target_class=target)[0]
            base = denormalize(image, mean, std).permute(1, 2, 0).cpu().numpy()
            overlay = overlay_cam(
                image,
                heatmap,
                mean=mean,
                std=std,
                alpha=alpha,
                colormap=colormap,
            )
            filename = f"gradcam_{args.split}_{index:06d}_{_safe_name(pred_name)}.png"
            _save_pair(
                base,
                overlay,
                true_name,
                pred_name,
                confidence,
                output_dir / filename,
            )
            cards.append(
                {
                    "overlay": overlay,
                    "true_name": true_name,
                    "pred_name": pred_name,
                    "confidence": confidence,
                }
            )
            metadata.append(
                {
                    "index": index,
                    "path": dataset.path_for_index(index),
                    "true_label": true_label,
                    "true_name": true_name,
                    "predicted_label": predicted_label,
                    "predicted_name": pred_name,
                    "confidence": confidence,
                    "correct": bool(true_label == predicted_label),
                    "gradcam_file": filename,
                }
            )
    finally:
        gradcam.remove()

    _save_grid(cards, args.split, selection, output_dir / f"gradcam_grid_{args.split}.png")
    write_json(
        output_dir / f"gradcam_selection_{args.split}.json",
        {
            "split": args.split,
            "selection": selection,
            "num_selected": len(selected),
            "seed": seed,
            "alpha": alpha,
            "colormap": colormap,
            "predictions": source,
            "samples": metadata,
        },
    )
    LOGGER.info("Saved %d Grad-CAM samples to %s", len(selected), output_dir)


if __name__ == "__main__":
    main()
