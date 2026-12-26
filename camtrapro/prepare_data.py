"""Build stratified, leakage-checked manifests for iWildCam/WILDS.

The generated manifest is intentionally explicit: every split points to concrete
image files and integer labels. Training/evaluation code never re-reads the
original metadata, so the exact sampled dataset can be archived with the code.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import load_config, resolve_project_path
from .utils import add_common_arguments, configure_logging, resolve_device, write_json

LOGGER = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
REQUIRED_SPLITS = ("train", "id_test", "ood_test")
PATH_CANDIDATES = ("filename", "file_name", "file", "image_path", "path", "image", "img")
LABEL_CANDIDATES = ("y", "label", "category_id", "class_id", "class", "category", "species")
SPLIT_CANDIDATES = ("split", "set", "subset", "domain_split")
DOMAIN_CANDIDATES = ("location", "camera", "site", "domain")
CATEGORY_ID_CANDIDATES = ("y", "label", "id", "category_id", "class_id")
CATEGORY_NAME_CANDIDATES = ("name", "class", "species", "common_name", "category")


@dataclass(frozen=True)
class RawRecord:
    """A record before labels are remapped and the manifest is written."""

    path: str
    label_key: str
    domain: str
    source_split: str


def _canonical(value: Any) -> str:
    """Convert CSV cells to stable strings, normalising integer floats."""
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if value.is_integer():
            return str(int(value))
    text = str(value).strip()
    if re.fullmatch(r"-?\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text


def _normalise_path(value: Any) -> str:
    text = str(value).strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _label_sort_key(label: str) -> tuple[int, int | str, str]:
    if re.fullmatch(r"-?\d+", label):
        return 0, int(label), label
    return 1, label.lower(), label


def _find_column(
    frame: pd.DataFrame,
    configured: str | None,
    candidates: Iterable[str],
    role: str,
) -> str:
    if configured:
        if configured not in frame.columns:
            raise KeyError(
                f"Configured {role} column {configured!r} is not present. "
                f"Available columns: {list(frame.columns)}"
            )
        return configured

    lower_to_actual = {str(column).lower(): str(column) for column in frame.columns}
    for candidate in candidates:
        actual = lower_to_actual.get(candidate.lower())
        if actual is not None:
            return actual
    raise KeyError(
        f"Could not find a {role} column. Tried {tuple(candidates)}. "
        f"Available columns: {list(frame.columns)}"
    )


def _as_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _read_categories(path: str | Path) -> dict[str, str]:
    """Load an optional category-id -> species-name mapping."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    id_column = _find_column(frame, None, CATEGORY_ID_CANDIDATES, "category id")
    name_column = _find_column(frame, None, CATEGORY_NAME_CANDIDATES, "category name")
    mapping: dict[str, str] = {}
    for _, row in frame.iterrows():
        key = _canonical(row[id_column])
        name = str(row[name_column]).strip()
        if key:
            mapping[key] = name or key
    return mapping


def _counts_by_label(records: Iterable[RawRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        counts[record.label_key] = counts.get(record.label_key, 0) + 1
    return counts


def _cap_per_class(
    records: list[RawRecord],
    limit: int,
    rng: random.Random,
) -> list[RawRecord]:
    """Take at most ``limit`` samples per class, stratified by label.

    A limit of zero means keep the complete split. Candidate lists are sorted
    before shuffling so that the result depends only on the seed, not on the row
    order of the original metadata file.
    """
    if limit < 0:
        raise ValueError("Per-class sampling limits must be >= 0.")
    if limit == 0:
        return sorted(records, key=lambda item: (item.path, item.source_split))

    groups: dict[str, list[RawRecord]] = {}
    for record in records:
        groups.setdefault(record.label_key, []).append(record)

    selected: list[RawRecord] = []
    for label in sorted(groups, key=_label_sort_key):
        group = sorted(groups[label], key=lambda item: (item.path, item.source_split))
        rng.shuffle(group)
        selected.extend(group[:limit])
    return sorted(selected, key=lambda item: (item.path, item.source_split))


def _stratified_holdout(
    records: list[RawRecord],
    fraction: float,
    rng: random.Random,
) -> tuple[list[RawRecord], list[RawRecord]]:
    """Split each class into train/validation with the same sampling fraction."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {fraction}")

    if fraction == 0.0:
        return sorted(records, key=lambda item: (item.path, item.source_split)), []

    groups: dict[str, list[RawRecord]] = {}
    for record in records:
        groups.setdefault(record.label_key, []).append(record)

    train_records: list[RawRecord] = []
    val_records: list[RawRecord] = []
    for label in sorted(groups, key=_label_sort_key):
        group = sorted(groups[label], key=lambda item: (item.path, item.source_split))
        rng.shuffle(group)
        if len(group) < 2:
            train_records.extend(group)
            continue
        n_val = max(1, min(len(group) - 1, int(round(len(group) * fraction))))
        val_records.extend(group[:n_val])
        train_records.extend(group[n_val:])

    return (
        sorted(train_records, key=lambda item: (item.path, item.source_split)),
        sorted(val_records, key=lambda item: (item.path, item.source_split)),
    )


def _read_metadata_source(
    source: dict[str, Any],
    ignored_labels: set[str],
    record_type: Any,
) -> tuple[dict[str, list[RawRecord]], dict[str, Any], dict[str, str]]:
    metadata_path = resolve_project_path(source["metadata_csv"])
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata CSV not found: {metadata_path}. "
            "Download iWildCam/WILDS and check source.metadata_csv."
        )
    frame = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    columns = source.get("columns") or {}

    path_column = _find_column(frame, columns.get("path"), PATH_CANDIDATES, "image path")
    label_column = _find_column(frame, columns.get("label"), LABEL_CANDIDATES, "label")
    split_column = _find_column(frame, columns.get("split"), SPLIT_CANDIDATES, "split")
    domain_column: str | None = None
    configured_domain = columns.get("domain")
    if configured_domain:
        domain_column = _find_column(frame, configured_domain, DOMAIN_CANDIDATES, "domain")

    source_split_map = source["split_map"]
    source_to_output: dict[str, str] = {}
    for output_split, raw_values in source_split_map.items():
        for raw_value in _as_list(raw_values):
            # One official split must not silently feed two evaluation domains.
            if raw_value in source_to_output and source_to_output[raw_value] != output_split:
                raise ValueError(
                    f"Source split {raw_value!r} is mapped to both "
                    f"{source_to_output[raw_value]!r} and {output_split!r}."
                )
            source_to_output[raw_value] = output_split

    pools: dict[str, list[RawRecord]] = {name: [] for name in (*REQUIRED_SPLITS,)}
    source_counts: dict[str, int] = {}
    ignored = 0
    for _, row in frame.iterrows():
        raw_label = _canonical(row[label_column])
        raw_split = _canonical(row[split_column])
        if raw_split in source_counts:
            source_counts[raw_split] += 1
        else:
            source_counts[raw_split] = 1

        output_split = source_to_output.get(raw_split)
        if output_split not in pools:
            continue
        if raw_label in ignored_labels or not raw_label:
            ignored += 1
            continue

        path = _normalise_path(row[path_column])
        if not path:
            ignored += 1
            continue
        domain = _canonical(row[domain_column]) if domain_column is not None else raw_split
        pools[output_split].append(
            record_type(
                path=path,
                label_key=raw_label,
                domain=domain,
                source_split=raw_split,
            )
        )

    categories: dict[str, str] = {}
    if source.get("categories_csv"):
        categories_path = resolve_project_path(source["categories_csv"])
        if not categories_path.is_file():
            raise FileNotFoundError(f"Category file not found: {categories_path}")
        categories = _read_categories(categories_path)

    metadata_stats = {
        "metadata_csv": str(metadata_path),
        "source_split_counts": source_counts,
        "ignored_rows": ignored,
        "category_file": str(resolve_project_path(source["categories_csv"]))
        if source.get("categories_csv")
        else None,
    }
    return pools, metadata_stats, categories


def _directory_file_list(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _read_directory_source(
    source: dict[str, Any],
    image_root: Path,
) -> tuple[dict[str, list[RawRecord]], dict[str, Any], dict[str, str]]:
    split_dirs = source["split_dirs"]
    missing = [name for name in REQUIRED_SPLITS if name not in split_dirs]
    if missing:
        raise ValueError(f"source.split_dirs must define {REQUIRED_SPLITS}; missing {missing}.")

    train_root = image_root / str(split_dirs["train"])
    if not train_root.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_root}")
    train_classes = sorted(path.name for path in train_root.iterdir() if path.is_dir())
    if not train_classes:
        raise ValueError(
            f"No class subdirectories found under {train_root}. Expected "
            "train/<class_name>/<image files>."
        )

    pools: dict[str, list[RawRecord]] = {name: [] for name in (*REQUIRED_SPLITS,)}
    source_counts: dict[str, int] = {}
    skipped_test_classes: set[str] = set()
    for output_split in REQUIRED_SPLITS:
        split_root = image_root / str(split_dirs[output_split])
        if not split_root.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_root}")
        for class_dir in sorted(path for path in split_root.iterdir() if path.is_dir()):
            label = class_dir.name
            # Evaluation classes absent from the training label space cannot be
            # predicted. Keep them only if explicitly requested.
            if (
                output_split != "train"
                and label not in train_classes
                and bool(source.get("_drop_classes_without_train", True))
            ):
                skipped_test_classes.add(label)
                continue
            files = _directory_file_list(class_dir)
            source_counts[output_split] = source_counts.get(output_split, 0) + len(files)
            for file_path in files:
                relative = file_path.relative_to(image_root).as_posix()
                pools[output_split].append(
                    RawRecord(
                        path=relative,
                        label_key=label,
                        domain=output_split,
                        source_split=output_split,
                    )
                )

    for output_split in REQUIRED_SPLITS:
        if not pools[output_split]:
            raise ValueError(
                f"Directory split {output_split!r} produced no images. "
                "Check source.split_dirs and the folder layout."
            )

    if skipped_test_classes:
        LOGGER.warning(
            "Skipped test class directories not present in train: %s",
            sorted(skipped_test_classes),
        )
    metadata_stats = {
        "source_split_counts": source_counts,
        "split_dirs": {key: str(value) for key, value in split_dirs.items()},
        "skipped_test_classes": sorted(skipped_test_classes),
    }
    return pools, metadata_stats, {}


def _validate_files(
    pools: dict[str, list[RawRecord]],
    image_root: Path,
    drop_missing: bool,
) -> tuple[dict[str, list[RawRecord]], dict[str, Any]]:
    cleaned: dict[str, list[RawRecord]] = {name: [] for name in pools}
    missing: list[str] = []
    for split_name, records in pools.items():
        for record in records:
            candidate = image_root / record.path
            if candidate.is_file():
                cleaned[split_name].append(record)
            else:
                missing.append(record.path)

    if missing and not drop_missing:
        examples = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} referenced images do not exist, e.g. {examples}. "
            f"Check image_root={image_root}; set sampling.drop_missing_files=true "
            "to skip missing entries."
        )
    if missing:
        LOGGER.warning(
            "Dropped %d records whose images are missing under %s (first: %s)",
            len(missing),
            image_root,
            missing[0],
        )
    stats = {
        "missing_files": len(missing),
        "missing_examples": missing[:20],
    }
    return cleaned, stats


def _overlap_stats(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    path_sets = {split: {record["path"] for record in records} for split, records in splits.items()}
    names = sorted(path_sets)
    overlaps: dict[str, int] = {}
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            count = len(path_sets[first].intersection(path_sets[second]))
            if count:
                overlaps[f"{first}__{second}"] = count
    return overlaps


def build_manifest(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the manifest and its audit statistics without writing to disk."""
    source = config["source"]
    sampling = config["sampling"]
    seed = int(config.get("seed", 42))
    rng = random.Random(seed)
    format_name = str(source.get("format", "metadata")).lower()
    if format_name in {"wilds", "csv", "metadata"}:
        format_name = "metadata"
    if format_name not in {"metadata", "directory"}:
        raise ValueError(
            "source.format must be 'metadata' (WILDS/CSV) or 'directory'; "
            f"got {source.get('format')!r}"
        )

    image_root_raw = str(source["image_root"])
    image_root = resolve_project_path(image_root_raw)
    if not image_root.is_dir():
        raise FileNotFoundError(f"image_root does not exist or is not a directory: {image_root}")

    ignored_labels = {
        _canonical(value) for value in sampling.get("ignore_labels", []) if _canonical(value)
    }

    if format_name == "metadata":
        pools, source_stats, categories = _read_metadata_source(
            source,
            ignored_labels=ignored_labels,
            record_type=RawRecord,
        )
    else:
        source_with_flag = dict(source)
        source_with_flag["_drop_classes_without_train"] = bool(
            sampling.get("drop_classes_without_train", True)
        )
        pools, source_stats, categories = _read_directory_source(source_with_flag, image_root)

    for split_name in REQUIRED_SPLITS:
        if not pools[split_name]:
            raise ValueError(
                f"Source split {split_name!r} is empty after mapping. "
                "Check source.split_map (or directory layout)."
            )

    category_names = categories
    LOGGER.info(
        "Loaded %s records before sampling: %s",
        sum(len(records) for records in pools.values()),
        {name: len(records) for name, records in pools.items()},
    )

    # 1) Stratified few-shot cap on the training pool.
    train_pool = _cap_per_class(pools["train"], int(sampling.get("max_train_per_class", 0)), rng)
    # 2) Stratified validation hold-out from the sampled training data.
    val_fraction = float(sampling.get("val_fraction", 0.1))
    train_split, val_split = _stratified_holdout(train_pool, val_fraction, rng)
    # 3) Evaluation splits. Zero means keep the official split intact.
    id_split = _cap_per_class(pools["id_test"], int(sampling.get("max_id_test_per_class", 0)), rng)
    ood_split = _cap_per_class(
        pools["ood_test"], int(sampling.get("max_ood_test_per_class", 0)), rng
    )

    working: dict[str, list[RawRecord]] = {
        "train": train_split,
        "val": val_split,
        "id_test": id_split,
        "ood_test": ood_split,
    }

    # 4) Optional removal of classes that never occur in the training split.
    #    This is mainly for custom datasets; official iWildCam should retain the
    #    full label space by default.
    dropped_classes: list[str] = []
    if bool(sampling.get("drop_classes_without_train", False)):
        represented_train = {record.label_key for record in working["train"]}
        for split_name in working:
            kept: list[RawRecord] = []
            for record in working[split_name]:
                if record.label_key in represented_train:
                    kept.append(record)
                else:
                    dropped_classes.append(record.label_key)
            working[split_name] = kept

    # 5) Validate image files after sampling, so a bad root fails early with a
    #    concrete path instead of failing midway through an epoch.
    working, validation_stats = _validate_files(
        working,
        image_root,
        drop_missing=bool(sampling.get("drop_missing_files", True)),
    )

    # Missing files can remove the last training example of a class; re-apply
    # the optional label-space filter so no test-only class remains when asked.
    if bool(sampling.get("drop_classes_without_train", False)):
        represented_train = {record.label_key for record in working["train"]}
        for split_name in working:
            working[split_name] = [
                record for record in working[split_name] if record.label_key in represented_train
            ]

    for split_name in ("train", "id_test", "ood_test"):
        if not working[split_name]:
            raise ValueError(
                f"The final {split_name!r} split is empty after sampling/validation. "
                "Increase the per-class limit or check image_root."
            )
    if not working["val"]:
        LOGGER.warning(
            "Validation split is empty. Training requires at least two samples "
            "for some classes and train.mode/val_fraction set accordingly."
        )

    final_labels = sorted(
        {record.label_key for records in working.values() for record in records},
        key=_label_sort_key,
    )
    if not final_labels:
        raise ValueError("No labeled records remain after filtering.")
    classes = [category_names.get(label, label) for label in final_labels]
    label_to_index = {label: index for index, label in enumerate(final_labels)}

    manifest_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "val", "id_test", "ood_test"):
        manifest_splits[split_name] = [
            {
                "path": record.path,
                "label": label_to_index[record.label_key],
                "domain": record.domain,
                "source_split": record.source_split,
            }
            for record in sorted(
                working[split_name],
                key=lambda item: (item.label_key, item.path, item.source_split),
            )
        ]

    manifest = {
        "version": 1,
        "created_by": "camtrapro.prepare_data",
        "image_root": image_root_raw,
        "classes": classes,
        "splits": manifest_splits,
        "counts": {name: len(records) for name, records in manifest_splits.items()},
        "sampling": {
            "seed": seed,
            "max_train_per_class": int(sampling.get("max_train_per_class", 0)),
            "max_id_test_per_class": int(sampling.get("max_id_test_per_class", 0)),
            "max_ood_test_per_class": int(sampling.get("max_ood_test_per_class", 0)),
            "val_fraction": val_fraction,
            "drop_classes_without_train": bool(sampling.get("drop_classes_without_train", False)),
        },
    }

    overlaps = _overlap_stats(manifest_splits)
    if overlaps:
        LOGGER.warning("Image paths overlap across splits (possible leakage): %s", overlaps)

    stats = {
        "seed": seed,
        "source_format": format_name,
        "source": source_stats,
        "image_root": str(image_root),
        "num_classes": len(classes),
        "class_names": classes,
        "split_counts": {name: len(records) for name, records in manifest_splits.items()},
        "source_counts_unfiltered": _counts_by_label(
            [record for records in pools.values() for record in records]
        ),
        "train_class_counts": _counts_by_label(working["train"]),
        "val_class_counts": _counts_by_label(working["val"]),
        "classes_without_train": sorted(
            set(final_labels) - {record.label_key for record in working["train"]},
            key=_label_sort_key,
        ),
        "dropped_classes": sorted(set(dropped_classes), key=_label_sort_key),
        "overlaps": overlaps,
        "validation": validation_stats,
        "total_manifest_records": sum(len(records) for records in manifest_splits.values()),
    }
    return manifest, stats


def prepare_dataset(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build, write, and report a manifest from a data YAML config."""
    manifest, stats = build_manifest(config)

    manifest_path = resolve_project_path(config["output"]["manifest"])
    stats_path = resolve_project_path(config["output"]["stats"])
    if manifest_path.is_file():
        LOGGER.info("Overwriting existing manifest: %s", manifest_path)
    write_json(manifest_path, manifest)
    write_json(stats_path, stats)

    LOGGER.info("Manifest written to %s", manifest_path)
    LOGGER.info("Stats written to %s", stats_path)
    LOGGER.info(
        "Split counts: %s | classes: %d | overlaps: %s",
        stats["split_counts"],
        stats["num_classes"],
        stats["overlaps"] or "none",
    )
    if stats["classes_without_train"]:
        LOGGER.warning(
            "%d classes have no training images: %s",
            len(stats["classes_without_train"]),
            stats["classes_without_train"][:10],
        )
    return manifest, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create a stratified iWildCam/WILDS manifest.")
    add_common_arguments(parser)
    args = parser.parse_args(argv)
    config = load_config(args.config, args.overrides)
    configure_logging(config.get("logging", {}).get("level", "INFO"))
    # Validate the device argument even though preparation is CPU-only.
    resolve_device(args.device or config.get("device", "auto"))
    prepare_dataset(config)


if __name__ == "__main__":
    main()
