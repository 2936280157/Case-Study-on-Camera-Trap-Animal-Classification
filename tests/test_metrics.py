from __future__ import annotations

from pathlib import Path

import numpy as np

from camtrapro.metrics import (
    compute_metrics,
    confusion_matrix_array,
    generalization_gap,
    save_confusion_matrix,
    top_confusions,
)


def test_metrics_for_perfect_predictions() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 0, 1, 1, 2, 2]
    metrics = compute_metrics(y_true, y_pred, num_classes=3, class_names=["a", "b", "c"])
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert [row["support"] for row in metrics["per_class"]] == [2, 2, 2]


def test_metrics_expose_class_errors() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    metrics = compute_metrics(y_true, y_pred, num_classes=3)
    assert metrics["accuracy"] == 4 / 6
    assert 0.0 <= metrics["macro_f1"] < 1.0


def test_confusion_artifacts_and_shift_gap(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    matrix = confusion_matrix_array(y_true, y_pred, num_classes=3)
    assert matrix.shape == (3, 3)
    assert matrix.sum() == 6

    names = ["bear", "bird", "deer"]
    paths = save_confusion_matrix(matrix, names, tmp_path, "ood_test")
    assert Path(paths["confusion_png"]).is_file()
    assert Path(paths["confusion_csv"]).is_file()

    worst = top_confusions(matrix, names, top_k=2)
    assert len(worst) == 2
    assert all(item["count"] >= 1 for item in worst)

    id_metrics = compute_metrics(y_true, y_true, num_classes=3, class_names=names)
    ood_metrics = compute_metrics(y_true, y_pred, num_classes=3, class_names=names)
    gap = generalization_gap(id_metrics, ood_metrics)
    assert gap["accuracy"] > 0.0
    assert gap["macro_f1"] > 0.0
    assert gap["accuracy_relative_drop_percent"] > 0.0
