"""Shared figure helpers (training curves, confusion matrices)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_training_curves(history: dict, out_path: Path, title: str = "") -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="val")
    ax1.set(xlabel="epoch", ylabel="loss", title=f"Loss {title}")
    ax1.legend()
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="val")
    ax2.set(xlabel="epoch", ylabel="accuracy", title=f"Accuracy {title}")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names, out_path: Path,
                          labels=None, normalize: bool = True,
                          title: str = "Confusion matrix") -> None:
    if labels is None:
        labels = sorted(set(list(np.asarray(y_true)) + list(np.asarray(y_pred))))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if normalize:
        with np.errstate(all="ignore"):
            cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)
    names = [class_names[i] if i < len(class_names) else str(i) for i in labels]
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.5), max(5, n * 0.45)))
    sns.heatmap(cm, annot=(n <= 20), fmt=".2f" if normalize else "d",
                xticklabels=names, yticklabels=names, cmap="Blues",
                cbar=True, square=False, ax=ax, vmin=0, vmax=1 if normalize else None)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def top_confused_pairs(y_true, y_pred, class_names, k: int = 5):
    """Return the k most frequent (true!=pred) class pairs as readable strings."""
    from collections import Counter
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    wrong = y_true != y_pred
    pairs = Counter(zip(y_true[wrong].tolist(), y_pred[wrong].tolist()))
    out = []
    for (t, p), c in pairs.most_common(k):
        tn = class_names[t] if t < len(class_names) else str(t)
        pn = class_names[p] if p < len(class_names) else str(p)
        out.append((tn, pn, c))
    return out
