"""Optimizer and LR scheduler construction from the training config."""

import torch
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, ReduceLROnPlateau


def build_optimizer(model, cfg, device="cpu"):
    opt_cfg = cfg.get("optimizer", {})
    name = opt_cfg.get("name", "adamw").lower()
    lr = float(opt_cfg.get("lr", 1e-4))
    weight_decay = float(opt_cfg.get("weight_decay", 1e-4))
    params = [p for p in model.parameters() if p.requires_grad]

    if name == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return SGD(params, lr=lr, momentum=opt_cfg.get("momentum", 0.9),
                   weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer '{name}'")


def build_scheduler(optimizer, cfg, steps_per_epoch=None, total_epochs=30):
    """Build a scheduler, or return None if scheduling is disabled."""
    sch_cfg = cfg.get("scheduler", {})
    name = sch_cfg.get("name", "cosine").lower()

    if name == "none":
        return None
    if name == "cosine":
        return CosineAnnealingLR(optimizer,
                                 T_max=sch_cfg.get("t_max", total_epochs),
                                 eta_min=sch_cfg.get("eta_min", 1e-6))
    if name == "onecycle":
        if steps_per_epoch is None:
            raise ValueError("OneCycleLR needs steps_per_epoch")
        return OneCycleLR(optimizer,
                          max_lr=sch_cfg.get("lr", 1e-4),
                          total_steps=steps_per_epoch * total_epochs,
                          pct_start=sch_cfg.get("pct_start", 0.3))
    if name == "plateau":
        return ReduceLROnPlateau(optimizer,
                                 mode=sch_cfg.get("mode", "max"),
                                 patience=sch_cfg.get("patience", 3),
                                 factor=sch_cfg.get("factor", 0.5))
    raise ValueError(f"Unknown scheduler '{name}'")
