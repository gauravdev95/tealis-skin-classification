"""A shared classification head so all backbones end the same way.

Torchvision models have architecture-specific classifiers (resnet.fc,
efficientnet.classifier, ...). Replacing them with this head keeps the number
of outputs correct and lets us add dropout for MC Dropout later.
"""

import torch.nn as nn


class ClassificationHead(nn.Module):
    """Optional Dropout, then a Linear layer to num_classes."""

    def __init__(self, in_features, num_classes, dropout=0.0):
        super().__init__()
        self.in_features = int(in_features)
        self.num_classes = int(num_classes)

        layers = []
        if dropout > 0:
            self.dropout = nn.Dropout(p=dropout)
            layers.append(self.dropout)
        else:
            self.dropout = None

        self.fc = nn.Linear(self.in_features, self.num_classes)
        layers.append(self.fc)
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        return self.head(x)


def get_in_features(model, arch):
    if arch == "resnet50":
        return model.fc.in_features
    if arch == "efficientnet_b4":
        return model.classifier[1].in_features
    raise ValueError(f"Unknown architecture: {arch}")


def replace_head(model, arch, num_classes, dropout=0.0):
    """Swap the backbone's classifier for the shared head (in place)."""
    in_feat = get_in_features(model, arch)
    head = ClassificationHead(in_feat, num_classes, dropout=dropout)

    if arch == "resnet50":
        model.fc = head
    elif arch == "efficientnet_b4":
        model.classifier = head
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    return model
