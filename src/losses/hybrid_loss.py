"""Hybrid knowledge distillation losses combining response, feature, and attention terms."""

import math

from torch import Tensor
from torch.nn import functional as F

DEFAULT_FIXED_WEIGHTS: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
DEFAULT_RESPONSE_MIN: float = 0.2
DEFAULT_RESPONSE_MAX: float = 0.8


def _validate_loss_inputs(
    ce_loss: Tensor,
    response: Tensor,
    feature: Tensor,
    attention: Tensor,
    lambda_kd: float,
) -> None:
    if not math.isfinite(lambda_kd) or lambda_kd < 0:
        raise ValueError("lambda_kd must be non-negative and finite")
    if ce_loss.ndim != 1 or not (ce_loss.shape == response.shape == feature.shape == attention.shape):
        raise ValueError("ce_loss, response, feature, and attention must share 1D shape (batch,)")


def fixed_hybrid_loss(
    ce_loss: Tensor,
    response: Tensor,
    feature: Tensor,
    attention: Tensor,
    lambda_kd: float = 1.0,
    weights: tuple[float, float, float] = DEFAULT_FIXED_WEIGHTS,
) -> Tensor:
    """Return batch-mean CE plus fixed-weight combination of response, feature, and attention KD."""
    _validate_loss_inputs(ce_loss, response, feature, attention, lambda_kd)
    if len(weights) != 3:
        raise ValueError("weights must contain three values: (w_response, w_feature, w_attention)")

    w_r, w_f, w_a = weights
    if not all(math.isfinite(w) and w >= 0 for w in (w_r, w_f, w_a)):
        raise ValueError("weights must be non-negative and finite")
    if not math.isclose(w_r + w_f + w_a, 1.0, abs_tol=1e-6):
        raise ValueError("weights must sum to 1.0")

    kd_loss = w_r * response + w_f * feature + w_a * attention
    return (ce_loss + lambda_kd * kd_loss).mean()


def teacher_confidence(teacher_logits: Tensor) -> Tensor:
    """Return per-image confidence in [0, 1] from normalized Shannon entropy of teacher logits."""
    if teacher_logits.ndim != 2 or teacher_logits.shape[1] < 2:
        raise ValueError("teacher_logits must have shape (batch, classes) with at least 2 classes")

    probabilities = F.softmax(teacher_logits.detach(), dim=1)
    entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(dim=1)
    max_entropy = math.log(probabilities.shape[1])
    normalized_entropy = entropy / max_entropy
    return (1.0 - normalized_entropy).clamp(0.0, 1.0)


def dynamic_weights(
    teacher_logits: Tensor,
    response_min: float = DEFAULT_RESPONSE_MIN,
    response_max: float = DEFAULT_RESPONSE_MAX,
) -> tuple[Tensor, Tensor, Tensor]:
    """Map per-image teacher confidence to (w_response, w_feature, w_attention) summing to 1."""
    if not (math.isfinite(response_min) and math.isfinite(response_max)):
        raise ValueError("response_min and response_max must be finite")
    if not (0.0 <= response_min <= response_max <= 1.0):
        raise ValueError("response bounds must satisfy 0.0 <= response_min <= response_max <= 1.0")

    confidence = teacher_confidence(teacher_logits)
    response_weight = response_min + (response_max - response_min) * confidence
    feature_weight = (1.0 - response_weight) / 2.0
    attention_weight = feature_weight
    return response_weight, feature_weight, attention_weight


def dynamic_hybrid_loss(
    ce_loss: Tensor,
    response: Tensor,
    feature: Tensor,
    attention: Tensor,
    teacher_logits: Tensor,
    lambda_kd: float = 1.0,
    response_min: float = DEFAULT_RESPONSE_MIN,
    response_max: float = DEFAULT_RESPONSE_MAX,
) -> Tensor:
    """Combine CE with per-image confidence-weighted response, feature, and attention KD losses."""
    _validate_loss_inputs(ce_loss, response, feature, attention, lambda_kd)
    wr, wf, wa = dynamic_weights(
        teacher_logits,
        response_min=response_min,
        response_max=response_max,
    )
    if wr.shape != ce_loss.shape:
        raise ValueError("teacher_logits batch size must match per-image losses")

    kd_loss = wr * response + wf * feature + wa * attention
    return (ce_loss + lambda_kd * kd_loss).mean()
