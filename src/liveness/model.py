"""Backbones with a single-logit head (logit > 0  <=>  real)."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

SUPPORTED = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")


def build_model(name: str = "resnet18", pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 1))
    elif name == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    elif name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, 1))
    else:
        raise ValueError(f"Unknown model '{name}'. Choose from {SUPPORTED}.")
    return m


def gradcam_layer(model: nn.Module, name: str) -> nn.Module:
    """Last convolutional block, used as the Grad-CAM target."""
    if name == "resnet18":
        return model.layer4[-1]
    if name in ("mobilenet_v3_small", "efficientnet_b0"):
        return model.features[-1]
    raise ValueError(name)
