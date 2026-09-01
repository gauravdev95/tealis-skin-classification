"""Build a model from a name using a small registry.

Adding a model = add an entry to the registry + handle it in _build_backbone
and get_feature_extractor.
"""

import torchvision.models as tv

from src.models.classifier import replace_head

# name -> architecture tag
_MODEL_REGISTRY = {
    "resnet50": "resnet50",
    "efficientnet_b4": "efficientnet_b4",
}


def _build_backbone(name, pretrained):
    if name == "resnet50":
        weights = tv.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        return tv.resnet50(weights=weights)
    if name == "efficientnet_b4":
        weights = tv.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        return tv.efficientnet_b4(weights=weights)
    raise ValueError(
        f"Unknown model '{name}'. Available: {sorted(_MODEL_REGISTRY)}"
    )


def build_model(name, num_classes, pretrained=True, dropout=0.0):
    """Build a full classification model.

    Args:
        name: registered model name
        num_classes: output classes (7 for HAM10000)
        pretrained: use ImageNet weights
        dropout: head dropout prob (for MC Dropout later)
    """
    if name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {sorted(_MODEL_REGISTRY)}"
        )

    arch = _MODEL_REGISTRY[name]
    model = _build_backbone(name, pretrained=pretrained)
    return replace_head(model, arch, num_classes=num_classes, dropout=dropout)


def get_feature_extractor(model, name):
    """Return the conv feature module used for Grad-CAM hooks."""
    if name == "resnet50":
        return model.layer4
    if name == "efficientnet_b4":
        return model.features
    raise ValueError(f"Cannot find feature extractor for '{name}'")
