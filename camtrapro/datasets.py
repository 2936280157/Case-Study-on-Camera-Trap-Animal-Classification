"""Manifest-backed dataset, deterministic transforms, and dataloaders."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .config import resolve_project_path
from .utils import read_json

LOGGER = logging.getLogger(__name__)


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate the JSON manifest produced by prepare_data."""
    manifest = read_json(path)
    if not isinstance(manifest, dict):
        raise ValueError("Manifest root must be a JSON object.")
    if not manifest.get("classes"):
        raise ValueError("Manifest has no `classes` list.")
    if not isinstance(manifest.get("splits"), dict):
        raise ValueError("Manifest has no `splits` object.")
    if not manifest.get("image_root"):
        raise ValueError("Manifest has no `image_root` field.")

    num_classes = len(manifest["classes"])
    for split_name, records in manifest["splits"].items():
        for record in records:
            label = record.get("label")
            if label is None or not isinstance(label, int):
                raise ValueError(f"Record in split {split_name!r} has invalid label {label!r}.")
            if not 0 <= label < num_classes:
                raise ValueError(
                    f"Record label {label} is outside [0, {num_classes - 1}] "
                    f"for split {split_name!r}."
                )
            if not record.get("path"):
                raise ValueError(f"Record in split {split_name!r} has no path.")
    return manifest


def resolve_image_root(
    manifest: dict[str, Any],
    configured_image_root: str | None = None,
) -> Path:
    """Use data.image_root if provided, otherwise the manifest's image root."""
    raw = configured_image_root or manifest["image_root"]
    return resolve_project_path(raw)


def manifest_from_config(config: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    manifest_path = resolve_project_path(config["data"]["manifest"])
    manifest = load_manifest(manifest_path)
    image_root = resolve_image_root(manifest, config["data"].get("image_root"))
    return manifest, image_root


def build_transforms(config: dict[str, Any], train: bool) -> transforms.Compose:
    """Build the controlled augmentation pipeline from config.

    Training uses random resized crop, horizontal flip, and colour jitter exactly
    as proposed. Evaluation uses resize + centre crop and no randomness.
    """
    data_config = config["data"]
    image_size = int(data_config["image_size"])
    if image_size < 32:
        raise ValueError(f"image_size is too small: {image_size}")

    normalize = transforms.Normalize(
        mean=data_config["normalize"]["mean"],
        std=data_config["normalize"]["std"],
    )

    if train:
        augmentation = data_config["augmentation"]
        scale = tuple(float(value) for value in augmentation["random_resized_crop_scale"])
        ratio = tuple(float(value) for value in augmentation["random_resized_crop_ratio"])
        if len(scale) != 2 or len(ratio) != 2:
            raise ValueError("Crop scale/ratio must each have two values.")
        color = augmentation["color_jitter"]
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    image_size,
                    scale=scale,
                    ratio=ratio,
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=float(augmentation["horizontal_flip_prob"])),
                transforms.ColorJitter(
                    brightness=float(color["brightness"]),
                    contrast=float(color["contrast"]),
                    saturation=float(color["saturation"]),
                    hue=float(color["hue"]),
                ),
                transforms.ToTensor(),
                normalize,
            ]
        )

    resize_size = int(round(image_size / 0.875))
    return transforms.Compose(
        [
            transforms.Resize(
                resize_size,
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


class ManifestDataset(Dataset):
    """Camera-trap images described by a manifest split."""

    def __init__(
        self,
        manifest: dict[str, Any],
        split: str,
        image_root: str | Path,
        transform: transforms.Compose | None = None,
    ) -> None:
        if split not in manifest["splits"]:
            raise KeyError(
                f"Split {split!r} not found. Available splits: {sorted(manifest['splits'])}"
            )
        self.manifest = manifest
        self.split = split
        self.records = manifest["splits"][split]
        self.classes = manifest["classes"]
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        record = self.records[index]
        image_path = self.image_root / record["path"]
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Image referenced by the manifest does not exist: {image_path}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(f"Could not decode image: {image_path}") from exc

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = transforms.functional.to_tensor(image)

        label = int(record["label"])
        # The index is returned so evaluation can align predictions with paths.
        return image, label, index

    def path_for_index(self, index: int) -> str:
        return self.records[index]["path"]


def _seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker a deterministic, non-identical seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool | None = None,
) -> DataLoader:
    """Create a deterministic dataloader, including shuffling order."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=generator if shuffle else None,
        persistent_workers=num_workers > 0,
    )


def make_loader_for_split(
    config: dict[str, Any],
    manifest: dict[str, Any],
    image_root: Path,
    split: str,
    train: bool,
    batch_size: int | None = None,
    num_workers: int | None = None,
    seed: int | None = None,
) -> tuple[ManifestDataset, DataLoader]:
    """Convenience wrapper used by training, evaluation, and analysis scripts."""
    dataset = ManifestDataset(
        manifest,
        split,
        image_root,
        transform=build_transforms(config, train=train),
    )
    loader = build_dataloader(
        dataset,
        batch_size=int(batch_size or config["train"]["batch_size"]),
        shuffle=train,
        num_workers=int(config["data"]["num_workers"] if num_workers is None else num_workers),
        seed=int(config["seed"] if seed is None else seed),
    )
    return dataset, loader


def split_summary(manifest: dict[str, Any]) -> dict[str, int]:
    """Return the number of records per split."""
    return {name: len(records) for name, records in manifest["splits"].items()}


def denormalize(
    image: torch.Tensor,
    mean: list[float] | tuple[float, ...],
    std: list[float] | tuple[float, ...],
) -> torch.Tensor:
    """Undo ImageNet normalisation for visual inspection (returns [0, 1]).

    Expects a CHW tensor or a BCHW tensor. The output keeps the input layout.
    """
    mean_tensor = torch.as_tensor(mean, dtype=image.dtype, device=image.device)
    std_tensor = torch.as_tensor(std, dtype=image.dtype, device=image.device)
    if image.ndim == 4:
        mean_tensor = mean_tensor.view(1, -1, 1, 1)
        std_tensor = std_tensor.view(1, -1, 1, 1)
    elif image.ndim == 3:
        mean_tensor = mean_tensor.view(-1, 1, 1)
        std_tensor = std_tensor.view(-1, 1, 1)
    else:
        raise ValueError(f"Expected CHW or BCHW tensor, got shape {tuple(image.shape)}")
    return (image * std_tensor + mean_tensor).clamp(0.0, 1.0)
