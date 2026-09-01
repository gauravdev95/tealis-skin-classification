"""Loss construction, including class-weighted cross entropy.

HAM10000 is imbalanced (roughly 58x between the biggest and smallest class),
so a plain loss lets the model just predict the majority class. Weighting each
sample by inverse class frequency fixes this.
"""

import torch.nn as nn

from src.data.dataset import class_weights_from_json


def build_criterion(cfg, weights=None, weights_path=None, device="cpu"):
    """Build the loss from the training config.

    Pass either an explicit weight tensor or a path to class_weights.json.
    """
    loss_cfg = cfg.get("loss", {})
    name = loss_cfg.get("name", "weighted_crossentropy")
    label_smoothing = loss_cfg.get("label_smoothing", 0.0)

    weight = None
    if name == "weighted_crossentropy":
        if weights is not None:
            weight = weights
        elif weights_path is not None:
            weight = class_weights_from_json(weights_path)
        if weight is not None:
            weight = weight.to(device)

    if name in ("weighted_crossentropy", "crossentropy"):
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    raise ValueError(f"Unknown loss '{name}'")
