"""Generate a small synthetic dataset for end-to-end smoke testing.

The generated images are deliberately simple coloured animal silhouettes on
noisy backgrounds. They are not a substitute for iWildCam; their only purpose is
to verify that data preparation, training, ID/OOD evaluation, Grad-CAM, and
efficiency code run together without errors.
"""

from __future__ import annotations

import argparse
import logging
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from .config import resolve_project_path
from .utils import configure_logging, write_json

LOGGER = logging.getLogger(__name__)

CLASS_NAMES = ("bear", "bird", "deer", "fox")
CLASS_COLOURS = {
    "bear": (72, 48, 34),
    "bird": (42, 105, 168),
    "deer": (150, 102, 58),
    "fox": (190, 88, 34),
}


def _background(size: int, rng: np.random.Generator) -> Image.Image:
    top = rng.uniform(55, 115, size=3)
    bottom = rng.uniform(75, 150, size=3)
    gradient = np.linspace(top, bottom, size).reshape(size, 1, 3)
    noise = rng.normal(0.0, 7.0, size=(size, size, 3))
    array = np.clip(gradient + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _add_background_clutter(image: Image.Image, rng: random.Random) -> None:
    draw = ImageDraw.Draw(image)
    size = image.width
    for _ in range(5):
        x = rng.uniform(0, size)
        y = rng.uniform(size * 0.55, size)
        radius = rng.uniform(size * 0.03, size * 0.12)
        green = rng.randint(45, 110)
        draw.ellipse(
            [x - radius, y - radius * 0.6, x + radius, y + radius * 0.6],
            fill=(35, green, rng.randint(30, 70)),
        )


def _draw_animal(image: Image.Image, class_name: str, rng: random.Random) -> None:
    draw = ImageDraw.Draw(image)
    size = image.width
    colour = CLASS_COLOURS[class_name]
    scale = rng.uniform(0.78, 1.12)
    offset_x = rng.uniform(-0.03, 0.03) * size
    offset_y = rng.uniform(-0.02, 0.06) * size
    cx = size * 0.5 + offset_x
    cy = size * 0.58 + offset_y

    def box(x0: float, y0: float, x1: float, y1: float) -> list[float]:
        return [
            cx + x0 * size * scale,
            cy + y0 * size * scale,
            cx + x1 * size * scale,
            cy + y1 * size * scale,
        ]

    def line(points: list[tuple[float, float]], width: int) -> None:
        draw.line(
            [(cx + x * size * scale, cy + y * size * scale) for x, y in points],
            fill=colour,
            width=max(2, int(width * scale)),
        )

    if class_name == "deer":
        line([(-0.12, 0.28), (-0.10, 0.02)], 5)
        line([(-0.10, 0.08), (-0.17, -0.02)], 4)
        line([(0.02, 0.28), (0.02, 0.07)], 5)
        line([(0.02, 0.11), (0.09, 0.00)], 4)
        draw.ellipse(box(-0.28, -0.02, 0.22, 0.24), fill=colour)
        draw.ellipse(box(0.11, -0.14, 0.27, 0.04), fill=colour)
        draw.polygon(
            [
                (cx + 0.15 * size * scale, cy - 0.11 * size * scale),
                (cx + 0.21 * size * scale, cy - 0.24 * size * scale),
                (cx + 0.23 * size * scale, cy - 0.11 * size * scale),
            ],
            fill=colour,
        )
        for x in (-0.23, -0.06, 0.10):
            draw.rectangle(box(x, 0.20, x + 0.04, 0.43), fill=colour)
    elif class_name == "bear":
        draw.ellipse(box(-0.30, 0.02, 0.28, 0.33), fill=colour)
        draw.ellipse(box(0.12, -0.13, 0.30, 0.08), fill=colour)
        draw.ellipse(box(0.12, -0.18, 0.20, -0.08), fill=colour)
        draw.ellipse(box(0.24, -0.18, 0.32, -0.08), fill=colour)
        for x in (-0.27, -0.08, 0.12):
            draw.rectangle(box(x, 0.27, x + 0.08, 0.42), fill=colour)
    elif class_name == "bird":
        draw.ellipse(box(-0.26, -0.02, 0.18, 0.26), fill=colour)
        draw.ellipse(box(0.10, -0.18, 0.27, 0.02), fill=colour)
        draw.polygon(
            [
                (cx + 0.25 * size * scale, cy - 0.10 * size * scale),
                (cx + 0.38 * size * scale, cy - 0.04 * size * scale),
                (cx + 0.25 * size * scale, cy + 0.02 * size * scale),
            ],
            fill=(220, 170, 40),
        )
        draw.ellipse(box(-0.22, -0.02, 0.02, 0.10), fill=(30, 70, 125))
        line([(-0.23, 0.05), (0.22, 0.13)], 4)
    else:  # fox
        draw.ellipse(box(-0.24, 0.00, 0.20, 0.27), fill=colour)
        draw.polygon(
            [
                (cx + 0.10 * size * scale, cy - 0.15 * size * scale),
                (cx + 0.28 * size * scale, cy - 0.01 * size * scale),
                (cx + 0.12 * size * scale, cy + 0.05 * size * scale),
            ],
            fill=colour,
        )
        draw.polygon(
            [
                (cx - 0.22 * size * scale, cy + 0.22 * size * scale),
                (cx - 0.38 * size * scale, cy + 0.10 * size * scale),
                (cx - 0.27 * size * scale, cy + 0.03 * size * scale),
            ],
            fill=colour,
        )
        for x in (-0.19, -0.08, 0.04):
            draw.rectangle(box(x, 0.25, x + 0.04, 0.42), fill=colour)


def _apply_ood(image: Image.Image, rng: random.Random) -> Image.Image:
    """Apply a random night, blur, occlusion, or noise shift."""
    mode = rng.choice(("night", "blur", "occlusion", "noise"))
    if mode == "night":
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.28, 0.45))
        image = ImageEnhance.Color(image).enhance(rng.uniform(0.1, 0.35))
        array = np.asarray(image, dtype=np.float32)
        array[..., 2] *= 1.15
        image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")
    elif mode == "blur":
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.5, 3.0)))
    elif mode == "occlusion":
        draw = ImageDraw.Draw(image)
        size = image.width
        width = int(size * rng.uniform(0.25, 0.42))
        height = int(size * rng.uniform(0.22, 0.38))
        x0 = rng.randint(0, size - width)
        y0 = rng.randint(0, size - height)
        draw.rectangle([x0, y0, x0 + width, y0 + height], fill=(8, 8, 8))
    else:
        array = np.asarray(image, dtype=np.float32)
        noise = np.random.default_rng(rng.randint(0, 2**32 - 1)).normal(
            0, rng.uniform(14, 28), size=array.shape
        )
        image = Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8), mode="RGB")
    return image


def generate_synthetic_dataset(
    root: str | Path,
    seed: int = 42,
    train_per_class: int = 32,
    id_per_class: int = 16,
    ood_per_class: int = 16,
    image_size: int = 224,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write train/id_test/ood_test class directories and return counts."""
    if image_size < 64 or image_size % 16 != 0:
        raise ValueError("image_size must be >= 64 and divisible by 16 (for ViT patches).")
    for value in (train_per_class, id_per_class, ood_per_class):
        if value < 1:
            raise ValueError("All per-class counts must be positive.")

    root = Path(root)
    classes = list(CLASS_NAMES)
    counts = {"train": {}, "id_test": {}, "ood_test": {}}
    split_counts = {
        "train": train_per_class,
        "id_test": id_per_class,
        "ood_test": ood_per_class,
    }

    if root.exists() and any(root.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Synthetic root is not empty: {root}. Pass --overwrite to regenerate."
            )
        for split in ("train", "id_test", "ood_test"):
            split_dir = root / split
            if split_dir.exists():
                shutil.rmtree(split_dir)

    for split, count in split_counts.items():
        for class_index, class_name in enumerate(classes):
            output_dir = root / split / class_name
            output_dir.mkdir(parents=True, exist_ok=True)
            for image_index in range(count):
                # Independent deterministic RNG per image.
                local_seed = (
                    seed
                    + {"train": 0, "id_test": 100_000, "ood_test": 200_000}[split]
                    + class_index * 10_000
                    + image_index
                )
                rng = random.Random(local_seed)
                np_rng = np.random.default_rng(local_seed)
                image = _background(image_size, np_rng)
                _add_background_clutter(image, rng)
                _draw_animal(image, class_name, rng)
                if split == "ood_test":
                    image = _apply_ood(image, rng)
                filename = f"{class_name}_{image_index:04d}.jpg"
                image.save(output_dir / filename, quality=92)
            counts[split][class_name] = count

    summary = {
        "root": str(root),
        "seed": seed,
        "image_size": image_size,
        "splits": counts,
        "note": "Toy synthetic silhouettes for pipeline smoke tests only.",
    }
    write_json(root / "synthetic_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate toy synthetic training data.")
    parser.add_argument(
        "--root",
        default="data/synthetic/raw",
        help="Output root; relative paths are resolved from the repository root.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-class", type=int, default=32)
    parser.add_argument("--id-per-class", type=int, default=16)
    parser.add_argument("--ood-per-class", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    configure_logging("INFO")
    root = resolve_project_path(args.root)
    summary = generate_synthetic_dataset(
        root,
        seed=args.seed,
        train_per_class=args.train_per_class,
        id_per_class=args.id_per_class,
        ood_per_class=args.ood_per_class,
        image_size=args.image_size,
        overwrite=args.overwrite,
    )
    LOGGER.info("Synthetic dataset written to %s", summary["root"])
    LOGGER.info("Counts: %s", summary["splits"])


if __name__ == "__main__":
    main()
