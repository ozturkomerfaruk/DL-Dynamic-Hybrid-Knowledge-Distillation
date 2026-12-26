"""Feature-based knowledge distillation using spatial cosine distance."""

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DEFAULT_STAGES: tuple[str, ...] = ("stage2", "stage3")


def feature_loss(
    student_features: Mapping[str, Tensor],
    teacher_features: Mapping[str, Tensor],
    adapters: nn.Module,
    stages: Sequence[str] = DEFAULT_STAGES,
) -> Tensor:
    """Return mean per-image cosine distance across adapted student and teacher stages."""
    if not stages:
        raise ValueError("stages must not be empty")

    for stage in stages:
        if stage not in student_features or stage not in teacher_features:
            raise ValueError(f"missing feature map for stage '{stage}'")

    projected_features = adapters({stage: student_features[stage] for stage in stages})
    stage_losses: list[Tensor] = []
    batch_size: int | None = None
    for stage in stages:
        if stage not in projected_features:
            raise ValueError(f"adapters did not return feature map for stage '{stage}'")
        fs = projected_features[stage]
        ft = teacher_features[stage].detach()
        if fs.ndim != 4 or fs.shape != ft.shape:
            raise ValueError(
                f"projected student and teacher features for '{stage}' must share shape "
                "(batch, channels, height, width)"
            )
        if batch_size is None:
            batch_size = fs.shape[0]
        elif fs.shape[0] != batch_size:
            raise ValueError("all feature stages must share the same batch size")

        similarity = F.cosine_similarity(fs, ft, dim=1, eps=1e-6)
        loss = (1.0 - similarity).mean(dim=(1, 2))
        stage_losses.append(loss)

    return torch.stack(stage_losses, dim=0).mean(dim=0)
