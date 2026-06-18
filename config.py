"""Centralized configuration, seeding, and device selection.

Everything tunable lives here so experiments are reproducible and the rest of
the codebase imports a single source of truth. Fixed seeds everywhere.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_PUBLIC = ROOT / "data" / "public"
DATA_MINE = ROOT / "data" / "mine"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
CONFIG_DIR = ROOT / "config"
CLASS_MAP_PATH = CONFIG_DIR / "class_map.yaml"

for _p in (DATA_PUBLIC, DATA_MINE, MODELS, OUTPUTS, CONFIG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --- Reproducibility -------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and torch. NOTE: torch.use_deterministic_algorithms
    is intentionally left OFF because several ops raise on the MPS backend;
    seeding alone is reproducible-enough for a portfolio project and the
    limitation is documented in the README."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except ImportError:  # torch not installed yet (e.g. doc tooling)
        pass


def get_device():
    """Prefer Apple-Silicon MPS, fall back to CUDA, then CPU.

    Honor an explicit DEVICE env override (e.g. DEVICE=cpu) for debugging or to
    avoid GPU contention when running two jobs at once.
    """
    import torch

    forced = os.environ.get("DEVICE", "").strip().lower()
    if forced:
        return torch.device(forced)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# Make any unimplemented MPS op silently fall back to CPU rather than crash.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


# --- Hyperparameters -------------------------------------------------------
@dataclass(frozen=True)
class Cfg:
    # model
    backbone: str = "efficientnet_b0"      # swap to "resnet18"
    num_classes_gtsrb: int = 43
    img_size: int = 64                      # GTSRB signs are tiny; 64px is the
                                            # sweet spot for transfer + M3 speed

    # optimisation
    batch_size: int = 64
    epochs: int = 20
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    early_stop_patience: int = 5

    # fine-tuning
    finetune_epochs: int = 40
    finetune_lr_head: float = 1e-3
    finetune_lr_backbone: float = 1e-4
    freeze_until_stage: int = 4             # freeze early blocks on small data

    # data loading
    val_fraction: float = 0.15             # carved out of GTSRB train
    num_workers: int = 6                    # macOS spawn: guard entrypoints!
    persistent_workers: bool = True

    # smoke test (fast end-to-end sanity run)
    smoke_test: bool = False
    smoke_train_n: int = 512
    smoke_eval_n: int = 128
    smoke_epochs: int = 1


CFG = Cfg()
