"""MobileNetV2 student for CIFAR-100 knowledge distillation."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2


class StudentModel(nn.Module):
    """Return class logits and features at the teacher's spatial resolutions."""

    def __init__(self) -> None:
        super().__init__()
        self.model = mobilenet_v2(weights=None)
        self.model.classifier[1] = nn.Linear(self.model.last_channel, 100)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = images
        features: dict[str, torch.Tensor] = {}
        for index, layer in enumerate(self.model.features):
            x = layer(x)
            if index == 6:
                features["stage2"] = x
            elif index == 13:
                features["stage3"] = x

        x = F.adaptive_avg_pool2d(x, (1, 1))
        logits = self.model.classifier(torch.flatten(x, 1))
        return logits, features
