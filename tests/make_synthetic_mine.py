"""Generate a tiny SYNTHETIC data/mine fixture to validate the photo pipeline
(prepare_mine -> finetune -> error_analysis) without real photos.

Creates classes/instances/photos with condition tags so the grouped split,
leakage check, and condition breakdown can all be exercised. The images are
crude colored shapes — enough to flow through the pipeline, not to learn from.

Usage: python -m tests.make_synthetic_mine <out_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

# folder name -> drawing color (folders must exist in config/class_map.yaml)
CLASSES = {
    "stop": (200, 30, 30),
    "yield": (220, 180, 40),
    "priority_road": (240, 220, 40),
    "no_entry": (200, 40, 40),
    "children": (240, 200, 40),
}
TAGS = ["day_clear_clean", "night_rain_clean", "dusk_glare_clean",
        "day_clear_occluded"]


def make_image(color, seed) -> Image.Image:
    img = Image.new("RGB", (96, 96), (90, 90, 90))
    d = ImageDraw.Draw(img)
    off = (seed * 7) % 15
    d.ellipse([12 + off, 12, 84, 84 - off], fill=color, outline=(255, 255, 255))
    d.rectangle([36, 40, 60, 56], fill=(255, 255, 255))
    return img


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/_fixture_mine")
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for ci, (cls, color) in enumerate(CLASSES.items()):
        for inst in range(1, 4):  # 3 physical instances per class
            inst_dir = out / cls / f"{cls}_{inst:02d}"
            inst_dir.mkdir(parents=True, exist_ok=True)
            for k, tag in enumerate(TAGS):
                img = make_image(color, ci * 13 + inst * 5 + k)
                img.save(inst_dir / f"{cls}_{inst:02d}_{tag}.jpg")
                n += 1
    print(f"wrote {n} synthetic images across {len(CLASSES)} classes -> {out}")


if __name__ == "__main__":
    main()
