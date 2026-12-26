"""Attention-based knowledge distillation using L2-normalized spatial activation maps."""

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

DEFAULT_STAGES: tuple[str, ...] = ("stage2", "stage3")


def attention_map(features: Tensor) -> Tensor:
    """Return L2-normalized flattened mean-squared spatial attention for each image."""
    if features.ndim != 4:
        raise ValueError("features must have shape (batch, channels, height, width)")
    attention = features.pow(2).mean(dim=1).flatten(start_dim=1)
    return F.normalize(attention, p=2, dim=1, eps=1e-6)


def attention_loss(
    student_features: Mapping[str, Tensor],
    teacher_features: Mapping[str, Tensor],
    stages: Sequence[str] = DEFAULT_STAGES,
) -> Tensor:
    """Return mean per-image squared L2 distance between student and teacher attention maps."""
    if not stages:
        raise ValueError("stages must not be empty")

    for stage in stages:
        if stage not in student_features or stage not in teacher_features:
            raise ValueError(f"missing feature map for stage '{stage}'")

    stage_losses: list[Tensor] = []
    batch_size: int | None = None
    for stage in stages:
        fs = student_features[stage]
        ft = teacher_features[stage].detach()
        if fs.ndim != 4 or ft.ndim != 4:
            raise ValueError(
                f"student and teacher features for '{stage}' must have shape "
                "(batch, channels, height, width)"
            )
        if fs.shape[0] != ft.shape[0] or fs.shape[2:] != ft.shape[2:]:
            raise ValueError(
                f"student and teacher features for '{stage}' must share batch and spatial dimensions"
            )
        if batch_size is None:
            batch_size = fs.shape[0]
        elif fs.shape[0] != batch_size:
            raise ValueError("all feature stages must share the same batch size")

        student_attention = attention_map(fs)
        teacher_attention = attention_map(ft)
        loss = (student_attention - teacher_attention).pow(2).sum(dim=1)
        stage_losses.append(loss)

    return torch.stack(stage_losses, dim=0).mean(dim=0)
