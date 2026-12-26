"""Combine evaluation summaries into comparison tables and report figures."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_config, resolve_project_path
from .utils import read_json, write_json

LOGGER = logging.getLogger(__name__)


def _load_run(
    run_dir: Path,
    run_name: str,
    benchmark_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    evaluation_path = run_dir / "evaluation" / "summary.json"
    if not evaluation_path.is_file():
        return None
    evaluation = read_json(evaluation_path)
    split_metrics = evaluation.get("split_metrics", {})
    id_metrics = split_metrics.get("id_test", {})
    ood_metrics = split_metrics.get("ood_test", {})
    gap = evaluation.get("generalization_gap") or {}

    row: dict[str, Any] = {
        "run_name": evaluation.get("run_name", run_name),
        "model": evaluation.get("model"),
        "id_accuracy": id_metrics.get("accuracy"),
        "ood_accuracy": ood_metrics.get("accuracy"),
        "accuracy_gap": gap.get("accuracy"),
        "id_macro_f1": id_metrics.get("macro_f1"),
        "ood_macro_f1": ood_metrics.get("macro_f1"),
        "macro_f1_gap": gap.get("macro_f1"),
        "id_balanced_accuracy": id_metrics.get("balanced_accuracy"),
        "ood_balanced_accuracy": ood_metrics.get("balanced_accuracy"),
    }

    training_path = run_dir / "training_summary.json"
    if training_path.is_file():
        training = read_json(training_path)
        row["mode"] = training.get("mode")
        row["epochs"] = training.get("epochs")
        row["best_epoch"] = training.get("best_epoch")
        params = training.get("parameters", {})
        if params:
            row["parameters_millions"] = params.get("total", 0) / 1e6

    benchmark = benchmark_by_name.get(str(row["run_name"]))
    if benchmark:
        row["parameters_millions"] = benchmark.get("params_millions")
        row["size_mb"] = benchmark.get("size_mb")
        report_batch = None
        for key in benchmark.get("batch_metrics", {}):
            report_batch = key
            break
        # The benchmark payload's preferred batch is stored in the source file;
        # the caller injects it as a private key when reading.
        report_batch = benchmark.get("_report_batch", report_batch)
        if report_batch and report_batch in benchmark.get("batch_metrics", {}):
            row["fps"] = benchmark["batch_metrics"][report_batch]["fps"]
            row["fps_batch"] = int(report_batch)

    return row


def _save_comparison_plot(rows: list[dict[str, Any]], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [str(row["run_name"]) for row in rows]
    positions = np.arange(len(labels))
    width = 0.36

    figure, axes = plt.subplots(3, 1, figsize=(11, 10))
    titles = [
        ("Accuracy", "id_accuracy", "ood_accuracy", "ID", "OOD"),
        ("Macro-F1", "id_macro_f1", "ood_macro_f1", "ID", "OOD"),
    ]
    for axis, (title, id_key, ood_key, id_label, ood_label) in zip(axes[:2], titles):
        id_values = [float(row[id_key] or 0.0) for row in rows]
        ood_values = [float(row[ood_key] or 0.0) for row in rows]
        axis.bar(positions - width / 2, id_values, width, label=id_label, color="#4C78A8")
        axis.bar(positions + width / 2, ood_values, width, label=ood_label, color="#F58518")
        axis.set_title(f"{title}: ID vs OOD")
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel(title)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=20, ha="right")
        axis.legend()

    gaps = [float(row["accuracy_gap"] or 0.0) for row in rows]
    axes[2].bar(positions, gaps, color="#E45756")
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].set_title("Generalization gap (ID - OOD accuracy)")
    axes[2].set_ylabel("Accuracy drop")
    axes[2].set_xticks(positions)
    axes[2].set_xticklabels(labels, rotation=20, ha="right")

    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare trained runs.")
    parser.add_argument(
        "--config",
        default=str(resolve_project_path("configs/base.yaml")),
        help="Config supplying compare.runs and compare.benchmark_file.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Config override; repeatable.",
    )
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument("--benchmark", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config, args.overrides)
    output_root = resolve_project_path(config["paths"]["output_root"])
    run_names = args.runs or list(config.get("compare", {}).get("runs", []))
    if not run_names:
        raise ValueError("No runs supplied and compare.runs is empty.")
    benchmark_path = resolve_project_path(
        args.benchmark
        or config.get("compare", {}).get("benchmark_file", "outputs/benchmark/efficiency.json")
    )
    output_dir = Path(args.output_dir) if args.output_dir else output_root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmark_by_name: dict[str, dict[str, Any]] = {}
    if benchmark_path.is_file():
        payload = read_json(benchmark_path)
        report_batch = str(payload.get("report_batch", ""))
        for item in payload.get("models", []):
            benchmark_by_name[str(item["run_name"])] = {
                **item,
                "_report_batch": report_batch,
            }
    else:
        LOGGER.warning("Benchmark file not found; FPS columns will be omitted: %s", benchmark_path)

    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for run_name in run_names:
        row = _load_run(output_root / run_name, run_name, benchmark_by_name)
        if row is None:
            missing.append(run_name)
            LOGGER.warning("No evaluation summary for %s", run_name)
        else:
            rows.append(row)

    if not rows:
        raise FileNotFoundError(
            "None of the requested runs has an evaluation/summary.json. "
            "Run `python -m camtrapro.evaluate` first."
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "comparison.csv", index=False)
    write_json(
        output_dir / "comparison.json",
        {
            "runs_requested": run_names,
            "runs_missing": missing,
            "rows": rows,
        },
    )
    _save_comparison_plot(rows, output_dir / "comparison_id_ood.png")
    LOGGER.info("Comparison written to %s", output_dir)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
