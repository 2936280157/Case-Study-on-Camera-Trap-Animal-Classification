"""Measure parameters, checkpoint size, latency, and FPS for each architecture."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import torch

from .config import load_config, resolve_project_path
from .datasets import load_manifest
from .engine import amp_is_enabled, build_model_from_config
from .models import count_parameters
from .utils import (
    configure_logging,
    environment_info,
    resolve_device,
    seed_everything,
    write_json,
)

LOGGER = logging.getLogger(__name__)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and getattr(torch.backends, "mps", None) is not None:
        torch.mps.synchronize()


def _measure_batch_size(
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    image_size: int,
    warmup_iters: int,
    timed_iters: int,
    amp_enabled: bool,
) -> dict[str, float]:
    """Time a fixed number of forward passes after warm-up."""
    if warmup_iters < 0 or timed_iters < 1:
        raise ValueError("warmup_iters must be >= 0 and timed_iters must be >= 1.")
    inputs = torch.randn(batch_size, 3, image_size, image_size, device=device)

    model.eval()
    with torch.inference_mode():
        for _ in range(warmup_iters):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                model(inputs)
        _synchronize(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(timed_iters):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                model(inputs)
        _synchronize(device)
        elapsed = time.perf_counter() - started
        peak_memory_mb = (
            torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else None
        )

    return {
        "fps": float((timed_iters * batch_size) / max(elapsed, 1e-9)),
        "latency_ms": float(elapsed / timed_iters * 1000.0),
        "latency_ms_per_image": float(elapsed / (timed_iters * batch_size) * 1000.0),
        "peak_memory_mb": float(peak_memory_mb) if peak_memory_mb is not None else None,
    }


def _plot_efficiency(records: list[dict[str, Any]], report_batch: str, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [record["run_name"] for record in records]
    fps = [record["batch_metrics"][report_batch]["fps"] for record in records]
    params = [record["params_millions"] for record in records]
    positions = np.arange(len(labels))

    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    left.bar(positions, params, color="#4C78A8")
    left.set_title("Model parameters")
    left.set_ylabel("Millions of parameters")
    left.set_xticks(positions)
    left.set_xticklabels(labels, rotation=25, ha="right")

    right.bar(positions, fps, color="#F58518")
    right.set_title(f"Inference throughput (batch={report_batch})")
    right.set_ylabel("Images per second (higher is better)")
    right.set_xticks(positions)
    right.set_xticklabels(labels, rotation=25, ha="right")
    figure.tight_layout()
    figure.savefig(output_dir / "efficiency.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark model efficiency.")
    parser.add_argument(
        "--configs",
        nargs="+",
        required=True,
        help="One or more model YAML configs to benchmark.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value for every benchmarked config; repeatable.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help="Optional label-space size; otherwise read from the manifest.",
    )
    parser.add_argument(
        "--use-pretrained",
        action="store_true",
        help="Instantiate ImageNet-pretrained weights (downloads may be required). "
        "Weights do not affect latency, so the default uses random initialisation.",
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    configs = [load_config(path, args.overrides) for path in args.configs]
    first_config = configs[0]
    output_root = resolve_project_path(first_config["paths"]["output_root"])
    output_dir = Path(args.output_dir) if args.output_dir else output_root / "benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging("INFO", log_file=output_dir / "benchmark.log")

    seed_everything(int(first_config.get("seed", 42)), deterministic=False)
    device = resolve_device(args.device or first_config.get("device", "auto"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    manifest = None
    if args.num_classes is None:
        manifest = load_manifest(resolve_project_path(first_config["data"]["manifest"]))
        num_classes = len(manifest["classes"])
    else:
        if args.num_classes < 1:
            raise ValueError("--num-classes must be positive.")
        num_classes = args.num_classes

    LOGGER.info("Device: %s | num_classes: %d", device, num_classes)
    records: list[dict[str, Any]] = []
    for config in configs:
        run_name = str(config.get("run_name") or config["model"]["name"])
        benchmark_config = config["benchmark"]
        batch_sizes = [int(value) for value in benchmark_config["batch_sizes"]]
        if not batch_sizes:
            raise ValueError("benchmark.batch_sizes cannot be empty.")
        if any(size < 1 for size in batch_sizes):
            raise ValueError("benchmark.batch_sizes must all be >= 1.")
        image_size = int(config["data"]["image_size"])
        amp_enabled = amp_is_enabled(device, bool(benchmark_config.get("amp", False)))

        # Efficiency is architecture-level. Avoiding downloads by default also
        # makes the benchmark deterministic and usable offline.
        model_config = dict(config["model"])
        model_config["pretrained"] = bool(args.use_pretrained)
        model = build_model_from_config(
            {**config, "model": model_config},
            num_classes=num_classes,
            device=device,
        )
        model.eval()
        param_info = count_parameters(model)

        batch_metrics: dict[str, Any] = {}
        for batch_size in batch_sizes:
            metrics = _measure_batch_size(
                model,
                device,
                batch_size=batch_size,
                image_size=image_size,
                warmup_iters=int(benchmark_config.get("warmup_iters", 10)),
                timed_iters=int(benchmark_config.get("timed_iters", 50)),
                amp_enabled=amp_enabled,
            )
            batch_metrics[str(batch_size)] = metrics
            LOGGER.info(
                "%s | batch %d | %.1f FPS | %.2f ms/batch | %.2f ms/image",
                run_name,
                batch_size,
                metrics["fps"],
                metrics["latency_ms"],
                metrics["latency_ms_per_image"],
            )

        record = {
            "run_name": run_name,
            "model": config["model"]["name"],
            "pretrained": bool(args.use_pretrained),
            "mode": config.get("train", {}).get("mode", "full"),
            "params_total": param_info["total"],
            "params_trainable": param_info["trainable"],
            "params_millions": param_info["total"] / 1e6,
            "size_mb": param_info["size_bytes"] / (1024**2),
            "image_size": image_size,
            "num_classes": num_classes,
            "amp": amp_enabled,
            "batch_metrics": batch_metrics,
        }
        records.append(record)
        del model

    report_batch = str(first_config["benchmark"].get("report_batch_size", "32"))
    measured_batches = records[0]["batch_metrics"]
    if report_batch not in measured_batches:
        fallback = str(first_config["benchmark"]["batch_sizes"][-1])
        report_batch = fallback if fallback in measured_batches else next(iter(measured_batches))
        LOGGER.warning("report_batch_size not measured; plotting batch %s instead.", report_batch)

    payload = {
        "device": str(device),
        "environment": environment_info(),
        "report_batch": report_batch,
        "models": records,
    }
    write_json(output_dir / "efficiency.json", payload)

    # Flat CSV for use in a results table.
    import pandas as pd

    rows = []
    for record in records:
        row = {
            "run_name": record["run_name"],
            "model": record["model"],
            "params_millions": record["params_millions"],
            "size_mb": record["size_mb"],
        }
        for batch_size, values in record["batch_metrics"].items():
            row[f"fps_batch_{batch_size}"] = values["fps"]
            row[f"latency_ms_batch_{batch_size}"] = values["latency_ms"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "efficiency.csv", index=False)

    _plot_efficiency(records, report_batch, output_dir)
    LOGGER.info("Efficiency results written to %s", output_dir)


if __name__ == "__main__":
    main()
