"""Explore the GTSRB dataset: counts, class balance, sample grid.

Usage: python -m src.explore_data
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import GTSRB

from config import DATA_PUBLIC, OUTPUTS
from src.gtsrb_classes import class_name


def main():
    train = GTSRB(root=str(DATA_PUBLIC), split="train", download=True)
    test = GTSRB(root=str(DATA_PUBLIC), split="test", download=True)
    train_labels = np.array([lab for _, lab in train._samples])
    test_labels = np.array([lab for _, lab in test._samples])
    n_classes = int(max(train_labels.max(), test_labels.max())) + 1

    print(f"GTSRB train images: {len(train_labels)}")
    print(f"GTSRB test  images: {len(test_labels)}")
    print(f"classes: {n_classes}")

    counts = np.bincount(train_labels, minlength=n_classes)
    imb = counts.max() / max(counts.min(), 1)
    print(f"per-class train counts: min={counts.min()} max={counts.max()} "
          f"mean={counts.mean():.0f}  imbalance ratio={imb:.1f}x")

    # Class-distribution bar chart.
    fig, ax = plt.subplots(figsize=(14, 5))
    order = np.argsort(counts)[::-1]
    ax.bar(range(n_classes), counts[order])
    ax.set_xticks(range(n_classes))
    ax.set_xticklabels([class_name(i) for i in order], rotation=90, fontsize=6)
    ax.set(ylabel="train images", title=f"GTSRB class distribution "
           f"(imbalance {imb:.1f}x)")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "class_distribution.png", dpi=130)
    plt.close(fig)
    print(f"saved {OUTPUTS / 'class_distribution.png'}")

    # Sample grid: 3 examples per class (first 12 classes for legibility).
    show_classes = list(range(min(12, n_classes)))
    per = 3
    fig, axes = plt.subplots(len(show_classes), per,
                             figsize=(per * 1.6, len(show_classes) * 1.6))
    by_class = {c: [] for c in show_classes}
    for path, lab in train._samples:
        if lab in by_class and len(by_class[lab]) < per:
            by_class[lab].append(path)
        if all(len(v) >= per for v in by_class.values()):
            break
    from PIL import Image
    for r, c in enumerate(show_classes):
        for k in range(per):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(by_class[c]):
                ax.imshow(Image.open(by_class[c][k]).convert("RGB"))
            if k == 0:
                ax.set_title(class_name(c), fontsize=6, loc="left")
    fig.suptitle("GTSRB samples (3 per class, first 12 classes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUTS / "sample_grid.png", dpi=130)
    plt.close(fig)
    print(f"saved {OUTPUTS / 'sample_grid.png'}")


if __name__ == "__main__":
    main()
