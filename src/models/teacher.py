"""ResNet34 teacher for CIFAR-100 knowledge distillation."""

import torch
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34


class TeacherModel(nn.Module):
    """Return class logits and two intermediate feature maps."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        self.model = resnet34(weights=weights)
        self.model.fc = nn.Linear(self.model.fc.in_features, 100)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.model.conv1(images)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        stage2 = self.model.layer2(x)
        stage3 = self.model.layer3(stage2)
        x = self.model.layer4(stage3)
        x = self.model.avgpool(x)
        logits = self.model.fc(torch.flatten(x, 1))
        return logits, {"stage2": stage2, "stage3": stage3}
