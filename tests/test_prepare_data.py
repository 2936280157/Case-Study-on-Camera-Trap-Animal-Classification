from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from camtrapro.datasets import ManifestDataset, load_manifest
from camtrapro.prepare_data import build_manifest, prepare_dataset
from camtrapro.synthetic import generate_synthetic_dataset


def test_directory_source_builds_stratified_val_and_intact_tests(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    generate_synthetic_dataset(
        raw,
        seed=7,
        train_per_class=5,
        id_per_class=2,
        ood_per_class=2,
        image_size=64,
        overwrite=True,
    )
    config = {
        "seed": 7,
        "source": {
            "format": "directory",
            "image_root": str(raw),
            "split_dirs": {"train": "train", "id_test": "id_test", "ood_test": "ood_test"},
        },
        "sampling": {
            "max_train_per_class": 4,
            "max_id_test_per_class": 0,
            "max_ood_test_per_class": 0,
            "val_fraction": 0.25,
            "drop_classes_without_train": True,
            "drop_missing_files": True,
            "ignore_labels": [],
        },
        "output": {
            "manifest": str(tmp_path / "manifest.json"),
            "stats": str(tmp_path / "stats.json"),
        },
    }

    manifest, stats = prepare_dataset(config)
    loaded = load_manifest(tmp_path / "manifest.json")

    assert loaded["classes"] == ["bear", "bird", "deer", "fox"]
    assert loaded["counts"] == {"train": 12, "val": 4, "id_test": 8, "ood_test": 8}
    assert stats["split_counts"] == loaded["counts"]
    assert stats["overlaps"] == {}
    assert stats["classes_without_train"] == []
    assert loaded["image_root"] == str(raw)

    dataset = ManifestDataset(loaded, "ood_test", raw)
    image, label, index = dataset[0]
    assert image.shape == (3, 64, 64)
    assert 0 <= label < 4
    assert index == 0
    assert dataset.path_for_index(0) == loaded["splits"]["ood_test"][0]["path"]


def test_metadata_source_reads_wilds_like_columns_and_category_names(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    rows = ["split,location,y,filename"]
    for split, count in (("train", 4), ("id_test", 2), ("test", 2)):
        for label in (0, 1):
            for index in range(count):
                filename = f"{split}_{label}_{index}.jpg"
                Image.fromarray(
                    np.full((12, 12, 3), (40 * label + index, 100, 150), dtype=np.uint8)
                ).save(image_root / filename)
                rows.append(f"{split},loc-{label},{label},{filename}")

    metadata = tmp_path / "metadata.csv"
    metadata.write_text("\n".join(rows) + "\n", encoding="utf-8")
    categories = tmp_path / "categories.csv"
    categories.write_text("y,name\n0,bear\n1,bird\n", encoding="utf-8")

    config = {
        "seed": 11,
        "source": {
            "format": "metadata",
            "metadata_csv": str(metadata),
            "categories_csv": str(categories),
            "image_root": str(image_root),
            "split_map": {
                "train": ["train"],
                "id_test": ["id_test"],
                "ood_test": ["test"],
            },
            "columns": {},
        },
        "sampling": {
            "max_train_per_class": 4,
            "max_id_test_per_class": 0,
            "max_ood_test_per_class": 0,
            "val_fraction": 0.5,
            "drop_classes_without_train": False,
            "drop_missing_files": True,
            "ignore_labels": [],
        },
        "output": {
            "manifest": str(tmp_path / "manifest.json"),
            "stats": str(tmp_path / "stats.json"),
        },
    }

    manifest, stats = build_manifest(config)
    assert manifest["classes"] == ["bear", "bird"]
    assert manifest["counts"] == {"train": 4, "val": 4, "id_test": 4, "ood_test": 4}
    assert stats["source"]["source_split_counts"] == {"train": 8, "id_test": 4, "test": 4}
    assert stats["overlaps"] == {}

    # Records in the manifest are concrete image paths, not raw metadata rows.
    first = manifest["splits"]["train"][0]
    assert (image_root / first["path"]).is_file()
    assert first["label"] in (0, 1)
