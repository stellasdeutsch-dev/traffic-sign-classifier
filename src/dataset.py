"""Datasets, transforms and dataloaders for GTSRB and the user's own photos.

Augmentation is deliberately geometry-light / photometric-heavy: traffic signs
are rigid, planar and upright, and crucially we DO NOT flip — mirroring turns
"Turn left ahead" into "Turn right ahead" (a different class).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import GTSRB

from config import CFG, SEED


# --- Transforms ------------------------------------------------------------
def build_transforms(img_size: int, mean, std, train: bool):
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), shear=8),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                    saturation=0.2, hue=0.02),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.12)),  # occlusion sim
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


# --- GTSRB -----------------------------------------------------------------
def _gtsrb_targets(ds: GTSRB) -> list[int]:
    """All integer labels of a GTSRB split, read once for stratification."""
    return [label for _, label in ds._samples]


def get_gtsrb_loaders(mean, std, smoke: bool = False):
    """Build train/val/test loaders for GTSRB.

    torchvision GTSRB ships only train+test, so a stratified, seeded validation
    split is carved out of train. The held-out test split is never touched
    until final evaluation.
    """
    from sklearn.model_selection import StratifiedShuffleSplit

    train_tf = build_transforms(CFG.img_size, mean, std, train=True)
    eval_tf = build_transforms(CFG.img_size, mean, std, train=False)

    full_train = GTSRB(root=str(_gtsrb_root()), split="train",
                       transform=train_tf, download=True)
    full_train_eval = GTSRB(root=str(_gtsrb_root()), split="train",
                            transform=eval_tf, download=False)
    test_ds = GTSRB(root=str(_gtsrb_root()), split="test",
                    transform=eval_tf, download=True)

    targets = np.array(_gtsrb_targets(full_train))
    idx = np.arange(len(targets))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=CFG.val_fraction,
                                 random_state=SEED)
    train_idx, val_idx = next(sss.split(idx, targets))

    train_subset = Subset(full_train, train_idx.tolist())
    val_subset = Subset(full_train_eval, val_idx.tolist())  # eval transform!

    if smoke:
        rng = np.random.default_rng(SEED)
        train_subset = Subset(full_train,
                              rng.choice(train_idx, min(CFG.smoke_train_n, len(train_idx)),
                                         replace=False).tolist())
        val_subset = Subset(full_train_eval,
                            rng.choice(val_idx, min(CFG.smoke_eval_n, len(val_idx)),
                                       replace=False).tolist())
        test_idx = rng.choice(len(test_ds), min(CFG.smoke_eval_n, len(test_ds)),
                              replace=False).tolist()
        test_ds = Subset(test_ds, test_idx)

    # train targets (train split only) for class weights — no leakage from val/test
    train_targets = targets[train_idx] if not smoke else \
        np.array([full_train._samples[i][1] for i in train_subset.indices])

    loaders = (
        _make_loader(train_subset, shuffle=True),
        _make_loader(val_subset, shuffle=False),
        _make_loader(test_ds, shuffle=False),
    )
    return loaders, train_targets


def _gtsrb_root() -> Path:
    from config import DATA_PUBLIC
    return DATA_PUBLIC


def _make_loader(ds, shuffle: bool) -> DataLoader:
    workers = 0 if CFG.smoke_test else CFG.num_workers
    return DataLoader(
        ds,
        batch_size=CFG.batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=False,                       # no benefit on MPS
        persistent_workers=CFG.persistent_workers and workers > 0,
    )


# --- User's own photos -----------------------------------------------------
class MineDataset(Dataset):
    """Reads a split of the manifest produced by prepare_mine.py.

    Returns (image_tensor, gtsrb_class_id, meta) where meta carries the
    filepath, instance id and parsed condition tags for error analysis.
    """

    def __init__(self, manifest: pd.DataFrame, split: str, transform):
        self.df = manifest[manifest["split"] == split].reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = Image.open(row["filepath"]).convert("RGB")
        img = self.transform(img)
        meta = {
            "filepath": row["filepath"],
            "instance_id": row["instance_id"],
            "tags": row["tags_str"],
        }
        return img, int(row["class_id"]), meta


def get_mine_loaders(manifest: pd.DataFrame, mean, std):
    train_tf = build_transforms(CFG.img_size, mean, std, train=True)
    eval_tf = build_transforms(CFG.img_size, mean, std, train=False)
    train_ds = MineDataset(manifest, "train", train_tf)
    val_ds = MineDataset(manifest, "val", eval_tf)
    test_ds = MineDataset(manifest, "test", eval_tf)
    return (
        _make_loader(train_ds, shuffle=True),
        _make_loader(val_ds, shuffle=False),
        _make_loader(test_ds, shuffle=False),
    )
