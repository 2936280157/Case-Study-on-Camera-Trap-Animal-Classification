"""Shared prediction-cache and sample-selection helpers for analysis scripts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import resolve_project_path
from .datasets import build_transforms, ManifestDataset
from .engine import run_inference, save_predictions_csv
from .utils import read_json

LOGGER = logging.getLogger(__name__)


def default_evaluation_dir(config: dict[str, Any]) -> Path:
    return (
        resolve_project_path(config["paths"]["output_root"])
        / str(config["run_name"])
        / "evaluation"
    )


def read_predictions(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"index", "label", "prediction", "confidence", "correct"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction CSV {path} is missing columns: {sorted(missing)}")
    return frame


def predictions_are_valid(frame: pd.DataFrame, split_size: int) -> bool:
    if len(frame) != split_size:
        return False
    if "index" not in frame.columns:
        return False
    indices = set(int(value) for value in frame["index"].tolist())
    return indices == set(range(split_size))


def ensure_predictions(
    config: dict[str, Any],
    manifest: dict[str, Any],
    image_root: Path,
    split: str,
    model: Any,
    device: Any,
    output_dir: str | Path,
    force: bool = False,
) -> pd.DataFrame:
    """Load cached predictions, or run inference and cache them if needed."""
    split_records = manifest["splits"].get(split)
    if split_records is None:
        raise KeyError(f"Split {split!r} not found. Available: {sorted(manifest['splits'])}")
    if not split_records:
        raise ValueError(f"Split {split!r} is empty.")

    output_dir = Path(output_dir)
    prediction_path = output_dir / f"predictions_{split}.csv"
    if prediction_path.is_file() and not force:
        frame = read_predictions(prediction_path)
        if predictions_are_valid(frame, len(split_records)):
            LOGGER.info("Using cached predictions: %s", prediction_path)
            return frame
        LOGGER.warning(
            "Cached predictions at %s do not match the split; recomputing.",
            prediction_path,
        )

    database = ManifestDataset(
        manifest,
        split,
        image_root,
        transform=build_transforms(config, train=False),
    )
    from .datasets import build_dataloader

    loader = build_dataloader(
        database,
        batch_size=int(config["eval"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["data"]["num_workers"]),
        seed=int(config.get("seed", 42)),
    )
    inference = run_inference(
        model,
        loader,
        device,
        amp_enabled=bool(config["eval"].get("amp", False)) and device.type == "cuda",
    )
    save_predictions_csv(inference, manifest, split, prediction_path)
    LOGGER.info("Wrote predictions: %s", prediction_path)
    return read_predictions(prediction_path)


def select_prediction_rows(
    frame: pd.DataFrame,
    selection: str,
    num_samples: int,
    seed: int,
) -> pd.DataFrame:
    """Select error/correct/random samples for galleries and Grad-CAM."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    if selection not in {"errors", "correct", "random"}:
        raise ValueError(
            f"Unknown selection {selection!r}; choose 'errors', 'correct', or 'random'."
        )

    if selection == "errors":
        selected = frame.loc[~frame["correct"].astype(bool)].sort_values(
            "confidence", ascending=False
        )
    elif selection == "correct":
        selected = frame.loc[frame["correct"].astype(bool)].sort_values(
            "confidence", ascending=False
        )
    else:
        rng = np.random.default_rng(seed)
        count = min(num_samples, len(frame))
        positions = np.sort(rng.choice(len(frame), size=count, replace=False))
        selected = frame.iloc[positions]

    if selected.empty:
        return selected
    return selected.head(num_samples).reset_index(drop=True)


def load_split_dataset(
    config: dict[str, Any],
    manifest: dict[str, Any],
    image_root: Path,
    split: str,
) -> ManifestDataset:
    """Dataset used for visual inspection; always deterministic evaluation mode."""
    return ManifestDataset(
        manifest,
        split,
        image_root,
        transform=build_transforms(config, train=False),
    )


def split_counts_from_summary(output_dir: str | Path) -> dict[str, int]:
    summary_path = Path(output_dir) / "summary.json"
    if not summary_path.is_file():
        return {}
    summary = read_json(summary_path)
    return {
        name: int(values.get("num_samples", 0))
        for name, values in summary.get("split_metrics", {}).items()
    }
