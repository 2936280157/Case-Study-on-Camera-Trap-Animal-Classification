"""Classification metrics, confusion-matrix artefacts, and shift gaps."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

LOGGER = logging.getLogger(__name__)


def compute_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, balanced accuracy, and per-class scores.

    Macro-F1 is the primary shift-robustness metric in the study because
    camera-trap class frequencies are highly imbalanced.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        precision_recall_fscore_support,
    )

    truth = np.asarray(y_true, dtype=np.int64)
    prediction = np.asarray(y_pred, dtype=np.int64)
    if truth.shape != prediction.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got {truth.shape} and {prediction.shape}."
        )
    if truth.size == 0:
        raise ValueError("Cannot compute metrics for an empty split.")
    labels = list(range(num_classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        prediction,
        labels=labels,
        average=None,
        zero_division=0,
    )

    names = list(class_names) if class_names is not None else [str(i) for i in labels]
    if len(names) != num_classes:
        raise ValueError(
            f"class_names length {len(names)} does not match num_classes={num_classes}."
        )

    per_class = [
        {
            "label": int(label),
            "name": names[label],
            "precision": float(precision[label]),
            "recall": float(recall[label]),
            "f1": float(f1[label]),
            "support": int(support[label]),
        }
        for label in labels
    ]

    return {
        "num_samples": int(truth.size),
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
    }


def confusion_matrix_array(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int,
) -> np.ndarray:
    from sklearn.metrics import confusion_matrix

    labels = list(range(num_classes))
    return confusion_matrix(
        np.asarray(y_true, dtype=np.int64),
        np.asarray(y_pred, dtype=np.int64),
        labels=labels,
    )


def save_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    output_dir: str | Path,
    split: str,
) -> dict[str, str]:
    """Save raw CSV and a readable normalised figure for a confusion matrix."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_classes = len(class_names)
    if matrix.shape != (n_classes, n_classes):
        raise ValueError(
            f"Confusion matrix shape {matrix.shape} does not match {n_classes} classes."
        )

    # The CSV keeps exact counts; the image normalises by true class so that
    # rare species remain visually comparable.
    pd.DataFrame(
        matrix,
        index=list(class_names),
        columns=list(class_names),
    ).to_csv(output_dir / f"confusion_matrix_{split}.csv")

    row_sums = matrix.sum(axis=1, keepdims=True).astype(np.float64)
    normalized = np.divide(
        matrix.astype(np.float64),
        row_sums,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums != 0,
    )

    side = max(6.0, min(28.0, 2.0 + 0.16 * n_classes))
    figure, axis = plt.subplots(figsize=(side, side))
    image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Row-normalised rate")

    # Avoid hundreds of overlapping tick labels for iWildCam's ~182 classes.
    stride = max(1, math.ceil(n_classes / 30))
    tick_positions = list(range(0, n_classes, stride))
    if tick_positions[-1] != n_classes - 1:
        tick_positions.append(n_classes - 1)
    tick_labels = [str(class_names[index]) for index in tick_positions]
    axis.set_xticks(tick_positions)
    axis.set_yticks(tick_positions)
    axis.set_xticklabels(tick_labels, rotation=90, fontsize=max(4, 10 - n_classes // 25))
    axis.set_yticklabels(tick_labels, fontsize=max(4, 10 - n_classes // 25))
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(f"Confusion matrix - {split} (row-normalised; n={int(matrix.sum())})")

    if n_classes <= 30:
        threshold = normalized.max() / 2.0 if normalized.size else 0.5
        for row in range(n_classes):
            for column in range(n_classes):
                count = int(matrix[row, column])
                if count == 0:
                    continue
                colour = "white" if normalized[row, column] > threshold else "black"
                axis.text(
                    column,
                    row,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=colour,
                )

    figure.tight_layout()
    figure_path = output_dir / f"confusion_matrix_{split}.png"
    figure.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    return {
        "confusion_png": str(figure_path),
        "confusion_csv": str(output_dir / f"confusion_matrix_{split}.csv"),
    }


def top_confusions(
    matrix: np.ndarray,
    class_names: Sequence[str],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """List the largest off-diagonal confusions for error analysis."""
    rows, columns = np.where(matrix > 0)
    entries = []
    for row, column in zip(rows, columns):
        if row == column:
            continue
        entries.append(
            {
                "true_label": int(row),
                "true_name": str(class_names[row]),
                "predicted_label": int(column),
                "predicted_name": str(class_names[column]),
                "count": int(matrix[row, column]),
            }
        )
    entries.sort(key=lambda item: (-item["count"], item["true_label"], item["predicted_label"]))
    return entries[:top_k]


def generalization_gap(
    id_metrics: dict[str, Any],
    ood_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Compute ID minus OOD performance for each headline metric."""
    result: dict[str, Any] = {}
    for key in ("accuracy", "balanced_accuracy", "macro_f1"):
        if key in id_metrics and key in ood_metrics:
            result[key] = float(id_metrics[key] - ood_metrics[key])

    id_accuracy = float(id_metrics.get("accuracy", 0.0))
    ood_accuracy = float(ood_metrics.get("accuracy", 0.0))
    result["accuracy_relative_drop_percent"] = (
        float((id_accuracy - ood_accuracy) / id_accuracy * 100.0) if id_accuracy > 0 else None
    )
    result["definition"] = "ID score minus OOD score (larger means more brittle)."
    return result
