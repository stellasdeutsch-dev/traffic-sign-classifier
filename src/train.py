"""Pretrain a timm backbone on GTSRB (43 classes).

Usage:
    python -m src.train --smoke-test      # ~1 min sanity run
    python -m src.train                   # full run (~30-60 min on M3 @ 64px)
    python -m src.train --backbone resnet18 --epochs 20
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import torch
import torch.nn as nn

from config import CFG, MODELS, OUTPUTS, get_device, set_seed
from src.dataset import get_gtsrb_loaders
from src.engine import evaluate, make_class_weights, train_one_epoch
from src.gtsrb_classes import class_names_list
from src.model import build_model, get_data_config
from src.plotting import plot_confusion_matrix, plot_training_curves, top_confused_pairs


def fit(cfg: CFG.__class__) -> Path:
    set_seed()
    device = get_device()
    smoke = cfg.smoke_test
    out_dir = OUTPUTS / ("smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS / ("smoke_pretrained_gtsrb.pt" if smoke else "pretrained_gtsrb.pt")
    print(f"Device: {device} | backbone: {cfg.backbone} | img_size: {cfg.img_size} "
          f"| smoke: {smoke}")

    # Build model first so we can read its expected normalization.
    model = build_model(cfg.backbone, cfg.num_classes_gtsrb,
                        pretrained=True).to(device)
    data_cfg = get_data_config(model)
    mean, std = data_cfg["mean"], data_cfg["std"]

    (train_loader, val_loader, test_loader), train_targets = get_gtsrb_loaders(
        mean, std, smoke=smoke)
    print(f"train={len(train_loader.dataset)}  val={len(val_loader.dataset)}  "
          f"test={len(test_loader.dataset)}")

    weights = make_class_weights(train_targets, cfg.num_classes_gtsrb).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights,
                                    label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    epochs = cfg.smoke_epochs if smoke else cfg.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    def save_ckpt(state, val_acc):
        torch.save({
            "model_state": state,
            "backbone": cfg.backbone,
            "num_classes": cfg.num_classes_gtsrb,
            "img_size": cfg.img_size,
            "data_config": {"mean": list(mean), "std": list(std)},
            "best_val_acc": val_acc,
            "cfg": dataclasses.asdict(cfg),
        }, ckpt_path)

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_acc, best_state, patience = 0.0, None, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va = evaluate(model, val_loader, criterion, device, collect=False)
        scheduler.step()
        dt = time.time() - t0
        ips = len(train_loader.dataset) / dt
        history["train_loss"].append(tr["loss"]); history["train_acc"].append(tr["acc"])
        history["val_loss"].append(va["loss"]); history["val_acc"].append(va["acc"])
        print(f"epoch {epoch:02d}/{epochs}  train_loss {tr['loss']:.3f} "
              f"acc {tr['acc']:.3f} | val_loss {va['loss']:.3f} acc {va['acc']:.3f} "
              f"| {dt:.1f}s ({ips:.0f} img/s)", flush=True)

        if va["acc"] > best_acc:
            best_acc = va["acc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
            save_ckpt(best_state, best_acc)   # checkpoint each improvement, so an
                                              # interrupted run never loses progress
        else:
            patience += 1
            if patience >= cfg.early_stop_patience and not smoke:
                print(f"early stopping at epoch {epoch} (best val acc {best_acc:.3f})")
                break

    # Restore best weights (already on disk) for the final test eval.
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"saved checkpoint -> {ckpt_path}  (best val acc {best_acc:.3f})", flush=True)

    # Final test eval + artifacts.
    plot_training_curves(history, out_dir / "training_curves.png", title="(GTSRB)")
    test = evaluate(model, test_loader, criterion, device, collect=True)
    print(f"GTSRB TEST accuracy: {test['acc']:.4f}")
    names = class_names_list()
    plot_confusion_matrix(test["targets"], test["preds"], names,
                          out_dir / "confusion_gtsrb.png",
                          labels=list(range(cfg.num_classes_gtsrb)),
                          title="GTSRB test confusion (normalized)")
    print("Top confused pairs (true -> pred, count):")
    for tn, pn, c in top_confused_pairs(test["targets"], test["preds"], names, k=8):
        print(f"  {tn}  ->  {pn}  ({c})")

    # Smoke test: verify the checkpoint reloads to identical logits.
    if smoke:
        _verify_reload(ckpt_path, model, test_loader, device)
    return ckpt_path


@torch.no_grad()
def _verify_reload(ckpt_path, model, loader, device):
    batch = next(iter(loader))
    images = batch[0].to(device)
    model.eval()
    before = model(images)
    ck = torch.load(ckpt_path, map_location=device)
    reloaded = build_model(ck["backbone"], ck["num_classes"], pretrained=False).to(device)
    reloaded.load_state_dict(ck["model_state"]); reloaded.eval()
    after = reloaded(images)
    max_diff = (before - after).abs().max().item()
    assert max_diff < 1e-4, f"checkpoint reload mismatch: {max_diff}"
    print(f"[smoke] checkpoint reload verified (max logit diff {max_diff:.2e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--backbone", default=CFG.backbone)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    overrides = {"backbone": args.backbone, "smoke_test": args.smoke_test}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    cfg = dataclasses.replace(CFG, **overrides)
    fit(cfg)


if __name__ == "__main__":
    main()
