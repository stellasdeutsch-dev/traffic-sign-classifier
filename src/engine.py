"""Reusable train/eval loop primitives shared by train.py and finetune.py."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def make_class_weights(targets, num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights computed from the TRAIN split only.

    Classes absent from the train split get weight 0 (they never appear as
    targets); present classes are weighted by 1/freq, normalized to mean 1.
    """
    targets = np.asarray(list(targets)).astype(int)
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    weights = np.zeros(num_classes, dtype=np.float64)
    present = counts > 0
    weights[present] = 1.0 / counts[present]
    if present.any():
        weights[present] *= present.sum() / weights[present].sum()
    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(model, loader, optimizer, criterion, device) -> dict:
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for batch in loader:
        images, labels = batch[0].to(device), batch[1].to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(1) == labels).sum().item()
        total += images.size(0)
    return {"loss": total_loss / total, "acc": total_correct / total}


@torch.no_grad()
def evaluate(model, loader, criterion, device, collect: bool = True) -> dict:
    """Return loss/acc and (optionally) stacked preds/targets/probs/metas."""
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    all_probs, all_preds, all_targets, all_meta = [], [], [], []
    for batch in loader:
        images, labels = batch[0].to(device), batch[1].to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)
        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(1)
        total_correct += (preds == labels).sum().item()
        total += images.size(0)
        if collect:
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_targets.append(labels.cpu().numpy())
            if len(batch) > 2:
                all_meta.extend(_unbatch_meta(batch[2]))
    out = {"loss": total_loss / total, "acc": total_correct / total}
    if collect:
        out["probs"] = np.concatenate(all_probs) if all_probs else np.empty((0,))
        out["preds"] = np.concatenate(all_preds) if all_preds else np.empty((0,))
        out["targets"] = np.concatenate(all_targets) if all_targets else np.empty((0,))
        out["meta"] = all_meta
    return out


def _unbatch_meta(meta) -> list[dict]:
    """DataLoader collates list-of-dicts into dict-of-lists; invert it."""
    if isinstance(meta, dict):
        keys = list(meta.keys())
        n = len(meta[keys[0]])
        return [{k: meta[k][i] for k in keys} for i in range(n)]
    return list(meta)
