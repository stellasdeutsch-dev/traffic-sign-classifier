"""Fine-tune the GTSRB-pretrained model on the user's own photos.

Two-step story:
  1. ZERO-SHOT baseline — evaluate the pretrained 43-way model directly on the
     user's test set, restricting logits to the photographed subset S. This
     quantifies the clean-benchmark -> real-phone-photo domain gap with NO
     training, in the SAME label space we fine-tune in.
  2. FINE-TUNE the same 43-way head (early backbone frozen) on the user's train
     split; early-stop on the grouped val split; report the improvement.

Usage:
    python -m src.finetune                # after src.prepare_mine
    python -m src.finetune --smoke-test
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import CFG, MODELS, OUTPUTS, get_device, set_seed
from src.dataset import get_mine_loaders
from src.engine import evaluate, make_class_weights, train_one_epoch
from src.gtsrb_classes import class_names_list
from src.model import (build_model, freeze_backbone, get_data_config,
                       trainable_param_groups)
from src.plotting import plot_confusion_matrix, plot_training_curves


def load_pretrained(ckpt_path: Path, device):
    ck = torch.load(ckpt_path, map_location=device)
    model = build_model(ck["backbone"], ck["num_classes"], pretrained=False)
    model.load_state_dict(ck["model_state"])
    model.to(device)
    mean = tuple(ck["data_config"]["mean"])
    std = tuple(ck["data_config"]["std"])
    return model, ck, mean, std


@torch.no_grad()
def zero_shot_eval(model, loader, subset_ids, device) -> dict:
    """Restricted-logit inference: argmax only over the user's subset S."""
    model.eval()
    subset = sorted(subset_ids)
    mask = torch.full((model.get_classifier().out_features,), float("-inf"),
                      device=device)
    mask[torch.tensor(subset, device=device)] = 0.0
    preds, targets, probs = [], [], []
    correct, total = 0, 0
    for batch in loader:
        images, labels = batch[0].to(device), batch[1].to(device)
        logits = model(images) + mask              # kill non-subset classes
        p = torch.softmax(logits, dim=1)
        pred = logits.argmax(1)
        correct += (pred == labels).sum().item()
        total += images.size(0)
        preds.append(pred.cpu().numpy()); targets.append(labels.cpu().numpy())
        probs.append(p.cpu().numpy())
    return {
        "acc": correct / max(total, 1),
        "preds": np.concatenate(preds), "targets": np.concatenate(targets),
        "probs": np.concatenate(probs),
    }


def finetune(cfg, model, train_loader, val_loader, train_targets, device) -> dict:
    n_frozen = freeze_backbone(model, cfg.backbone, cfg.freeze_until_stage)
    print(f"froze {n_frozen} parameter tensors in early backbone stages")
    weights = make_class_weights(train_targets, cfg.num_classes_gtsrb).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    groups = trainable_param_groups(model, cfg.finetune_lr_head,
                                    cfg.finetune_lr_backbone)
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    epochs = cfg.smoke_epochs if cfg.smoke_test else cfg.finetune_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_acc, best_state, patience = 0.0, None, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va = evaluate(model, val_loader, criterion, device, collect=False)
        scheduler.step()
        history["train_loss"].append(tr["loss"]); history["train_acc"].append(tr["acc"])
        history["val_loss"].append(va["loss"]); history["val_acc"].append(va["acc"])
        print(f"epoch {epoch:02d}/{epochs}  train acc {tr['acc']:.3f} "
              f"| val acc {va['acc']:.3f}  ({time.time()-t0:.1f}s)", flush=True)
        if va["acc"] > best_acc:
            best_acc, patience = va["acc"], 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.early_stop_patience and not cfg.smoke_test:
                print(f"early stopping (best val acc {best_acc:.3f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": history, "best_val_acc": best_acc}


def run(cfg) -> Path:
    set_seed()
    device = get_device()
    smoke = cfg.smoke_test
    ckpt_in = MODELS / ("smoke_pretrained_gtsrb.pt" if smoke else "pretrained_gtsrb.pt")
    if not ckpt_in.exists():
        raise FileNotFoundError(f"Pretrained checkpoint missing: {ckpt_in}. "
                                "Run `python -m src.train` first.")
    manifest_path = OUTPUTS / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("outputs/manifest.csv missing. Run "
                                "`python -m src.prepare_mine` first.")
    manifest = pd.read_csv(manifest_path)
    subset_ids = sorted(manifest["class_id"].unique().tolist())
    names = class_names_list()
    out_dir = OUTPUTS / ("smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ck, mean, std = load_pretrained(ckpt_in, device)
    train_loader, val_loader, test_loader = get_mine_loaders(manifest, mean, std)
    train_targets = manifest[manifest.split == "train"]["class_id"].to_numpy()

    # 1) Zero-shot baseline.
    print("\n=== ZERO-SHOT baseline (no fine-tuning, restricted to your classes) ===")
    zs = zero_shot_eval(model, test_loader, subset_ids, device)
    print(f"zero-shot test accuracy: {zs['acc']:.4f}")
    plot_confusion_matrix(zs["targets"], zs["preds"], names,
                          out_dir / "confusion_zeroshot.png", labels=subset_ids,
                          title="Zero-shot (pretrained) test confusion")

    # 2) Fine-tune.
    print("\n=== FINE-TUNE on your photos ===")
    ft = finetune(cfg, model, train_loader, val_loader, train_targets, device)
    plot_training_curves(ft["history"], out_dir / "finetune_curves.png",
                         title="(fine-tune)")
    criterion = nn.CrossEntropyLoss()
    test = evaluate(model, test_loader, criterion, device, collect=True)
    print(f"\nfine-tuned test accuracy: {test['acc']:.4f}")
    plot_confusion_matrix(test["targets"], test["preds"], names,
                          out_dir / "confusion_finetuned.png", labels=subset_ids,
                          title="Fine-tuned test confusion")

    ckpt_out = MODELS / ("smoke_finetuned_mine.pt" if smoke else "finetuned_mine.pt")
    torch.save({
        "model_state": model.state_dict(),
        "backbone": ck["backbone"], "num_classes": ck["num_classes"],
        "img_size": ck["img_size"], "data_config": ck["data_config"],
        "subset_ids": subset_ids, "test_acc": test["acc"],
    }, ckpt_out)

    delta = test["acc"] - zs["acc"]
    print("\n" + "=" * 56)
    print(f"  DOMAIN-GAP RESULT")
    print(f"  zero-shot (pretrained):  {zs['acc']:.4f}")
    print(f"  fine-tuned on my photos: {test['acc']:.4f}")
    print(f"  improvement:             {delta:+.4f}  ({delta*100:+.1f} pts)")
    print("=" * 56)
    print(f"saved fine-tuned model -> {ckpt_out}")
    return ckpt_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    cfg = dataclasses.replace(CFG, smoke_test=args.smoke_test)
    run(cfg)


if __name__ == "__main__":
    main()
