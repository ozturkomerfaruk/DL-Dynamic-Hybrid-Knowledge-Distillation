"""Distillation loss functions and unified loss dispatcher."""

from collections.abc import Mapping, Sequence
from enum import Enum
import math

from torch import Tensor, nn
from torch.nn import functional as F

from src.losses.attention_loss import attention_loss, attention_map
from src.losses.feature_loss import DEFAULT_STAGES, feature_loss
from src.losses.hybrid_loss import (
    DEFAULT_FIXED_WEIGHTS,
    DEFAULT_RESPONSE_MAX,
    DEFAULT_RESPONSE_MIN,
    dynamic_hybrid_loss,
    dynamic_weights,
    fixed_hybrid_loss,
    teacher_confidence,
)
from src.losses.response_loss import response_loss

__all__ = [
    "TrainingMethod",
    "attention_loss",
    "attention_map",
    "compute_loss",
    "dynamic_hybrid_loss",
    "dynamic_weights",
    "feature_loss",
    "fixed_hybrid_loss",
    "response_loss",
    "teacher_confidence",
]


class TrainingMethod(str, Enum):
    """Supported supervised and knowledge distillation training methods."""

    TEACHER = "teacher"
    BASELINE = "baseline"
    RESPONSE = "response"
    FEATURE = "feature"
    ATTENTION = "attention"
    HYBRID_FIXED = "hybrid_fixed"
    HYBRID_DYNAMIC = "hybrid_dynamic"

    @property
    def uses_teacher(self) -> bool:
        return self not in (TrainingMethod.TEACHER, TrainingMethod.BASELINE)

    @property
    def uses_adapters(self) -> bool:
        return self in (
            TrainingMethod.FEATURE,
            TrainingMethod.HYBRID_FIXED,
            TrainingMethod.HYBRID_DYNAMIC,
        )


def parse_training_method(method: str | TrainingMethod) -> TrainingMethod:
    """Validate and coerce a string or enum into a TrainingMethod."""
    if isinstance(method, TrainingMethod):
        return method
    try:
        return TrainingMethod(method)
    except ValueError as exc:
        raise ValueError(f"Unknown training method: {method!r}") from exc


def compute_loss(
    method: str | TrainingMethod,
    student_logits: Tensor,
    labels: Tensor,
    student_features: Mapping[str, Tensor] | None = None,
    teacher_logits: Tensor | None = None,
    teacher_features: Mapping[str, Tensor] | None = None,
    adapters: nn.Module | None = None,
    temperature: float = 4.0,
    lambda_kd: float = 1.0,
    stages: Sequence[str] = DEFAULT_STAGES,
    fixed_weights: tuple[float, float, float] = DEFAULT_FIXED_WEIGHTS,
    response_min: float = DEFAULT_RESPONSE_MIN,
    response_max: float = DEFAULT_RESPONSE_MAX,
) -> Tensor:
    """Compute the scalar batch loss for any E0-E6 training method."""
    training_method = parse_training_method(method)
    ce = F.cross_entropy(student_logits, labels, reduction="none")

    if training_method in (TrainingMethod.TEACHER, TrainingMethod.BASELINE):
        return ce.mean()

    if not math.isfinite(lambda_kd) or lambda_kd < 0:
        raise ValueError("lambda_kd must be non-negative and finite")

    if training_method is TrainingMethod.RESPONSE:
        if teacher_logits is None:
            raise ValueError("response distillation requires teacher_logits")
        lr = response_loss(student_logits, teacher_logits, temperature)
        return (ce + lambda_kd * lr).mean()

    if training_method is TrainingMethod.FEATURE:
        if student_features is None or teacher_features is None or adapters is None:
            raise ValueError("feature distillation requires student_features, teacher_features, and adapters")
        lf = feature_loss(student_features, teacher_features, adapters, stages=stages)
        return (ce + lambda_kd * lf).mean()

    if training_method is TrainingMethod.ATTENTION:
        if student_features is None or teacher_features is None:
            raise ValueError("attention distillation requires student_features and teacher_features")
        la = attention_loss(student_features, teacher_features, stages=stages)
        return (ce + lambda_kd * la).mean()

    if (
        teacher_logits is None
        or student_features is None
        or teacher_features is None
        or adapters is None
    ):
        raise ValueError(
            f"{training_method.value} distillation requires teacher_logits, "
            "student_features, teacher_features, and adapters"
        )

    lr = response_loss(student_logits, teacher_logits, temperature)
    lf = feature_loss(student_features, teacher_features, adapters, stages=stages)
    la = attention_loss(student_features, teacher_features, stages=stages)

    if training_method is TrainingMethod.HYBRID_FIXED:
        return fixed_hybrid_loss(
            ce, lr, lf, la, lambda_kd=lambda_kd, weights=fixed_weights
        )

    return dynamic_hybrid_loss(
        ce,
        lr,
        lf,
        la,
        teacher_logits,
        lambda_kd=lambda_kd,
        response_min=response_min,
        response_max=response_max,
    )
