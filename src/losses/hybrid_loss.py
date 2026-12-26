"""Hybrid knowledge distillation losses combining response, feature, and attention terms."""

import math

from torch import Tensor

DEFAULT_FIXED_WEIGHTS: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def fixed_hybrid_loss(
    ce_loss: Tensor,
    response: Tensor,
    feature: Tensor,
    attention: Tensor,
    lambda_kd: float = 1.0,
    weights: tuple[float, float, float] = DEFAULT_FIXED_WEIGHTS,
) -> Tensor:
    """Return batch-mean CE plus fixed-weight combination of response, feature, and attention KD."""
    if not math.isfinite(lambda_kd) or lambda_kd < 0:
        raise ValueError("lambda_kd must be non-negative and finite")
    if len(weights) != 3:
        raise ValueError("weights must contain three values: (w_response, w_feature, w_attention)")

    w_r, w_f, w_a = weights
    if not all(math.isfinite(w) and w >= 0 for w in (w_r, w_f, w_a)):
        raise ValueError("weights must be non-negative and finite")
    if not math.isclose(w_r + w_f + w_a, 1.0, abs_tol=1e-6):
        raise ValueError("weights must sum to 1.0")

    if ce_loss.ndim != 1 or not (ce_loss.shape == response.shape == feature.shape == attention.shape):
        raise ValueError("ce_loss, response, feature, and attention must share 1D shape (batch,)")

    kd_loss = w_r * response + w_f * feature + w_a * attention
    return (ce_loss + lambda_kd * kd_loss).mean()
