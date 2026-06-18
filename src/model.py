"""Backbone factory, head surgery, layer freezing, and Grad-CAM targeting.

We use timm so the ImageNet-pretrained backbone and its matching input
normalization come from one place. The pretraining stage builds a 43-way head;
fine-tuning keeps that same head (see finetune.py) so the zero-shot -> fine-tuned
domain-gap comparison stays in a single shared label space.
"""
from __future__ import annotations

import timm
import torch.nn as nn


def build_model(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Create a timm backbone with ImageNet weights and a `num_classes` head."""
    model = timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)
    return model


def get_data_config(model: nn.Module) -> dict:
    """Resolve the backbone's expected normalization (mean/std/interpolation).

    We override the spatial size with our own (64px) but reuse mean/std so
    pretraining, fine-tuning and inference all normalize identically.
    """
    return timm.data.resolve_model_data_config(model)


def replace_head(model: nn.Module, num_classes: int) -> None:
    """Swap the classifier head for a fresh `num_classes` linear layer.

    Only needed for the (rejected) k-way experiment; the main pipeline keeps
    the 43-way head. timm exposes `reset_classifier` for every architecture.
    """
    model.reset_classifier(num_classes=num_classes)


def freeze_backbone(model: nn.Module, backbone: str, freeze_until_stage: int) -> None:
    """Freeze early feature stages, leaving the last stage + head trainable.

    On a few-hundred-image personal dataset, fine-tuning the whole backbone
    overfits; freezing the early generic-feature stages is the standard fix
    (mirrors the 10-frozen-layer choice in the user's BCCD project).
    """
    # Always train BN/head; freeze the earliest parameter groups by name.
    if backbone.startswith("efficientnet"):
        # timm EfficientNet: conv_stem, bn1, blocks[0..6], conv_head, classifier
        freeze_prefixes = ("conv_stem", "bn1")
        freeze_prefixes += tuple(f"blocks.{i}" for i in range(freeze_until_stage))
    elif backbone.startswith("resnet"):
        # timm ResNet: conv1, bn1, layer1..layer4, fc
        stage_names = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]
        freeze_prefixes = tuple(stage_names[: max(0, freeze_until_stage)])
    else:
        freeze_prefixes = ()

    n_frozen = 0
    for name, param in model.named_parameters():
        if any(name.startswith(p + ".") or name == p for p in freeze_prefixes):
            param.requires_grad = False
            n_frozen += 1
    return n_frozen


def get_gradcam_target_layer(model: nn.Module, backbone: str):
    """Return the conv layer whose activations Grad-CAM visualizes."""
    if backbone.startswith("efficientnet"):
        return [model.blocks[-1]]          # last MBConv stage: spatially crisp CAMs
    if backbone.startswith("resnet"):
        return [model.layer4[-1]]          # last BasicBlock of final stage
    raise ValueError(f"No Grad-CAM target configured for backbone '{backbone}'")


def trainable_param_groups(model: nn.Module, lr_head: float, lr_backbone: float):
    """Two LR groups: low LR for backbone, higher LR for the classifier head."""
    head_params, backbone_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # timm classifier head is named 'classifier' (effnet) or 'fc' (resnet)
        if name.startswith("classifier") or name.startswith("fc"):
            head_params.append(param)
        else:
            backbone_params.append(param)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone})
    if head_params:
        groups.append({"params": head_params, "lr": lr_head})
    return groups
