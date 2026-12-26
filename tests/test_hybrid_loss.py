import math

import pytest
import torch
from torch.nn import functional as F

from src.losses.attention_loss import attention_loss
from src.losses.feature_loss import feature_loss
from src.losses.hybrid_loss import (
    dynamic_hybrid_loss,
    dynamic_weights,
    fixed_hybrid_loss,
    teacher_confidence,
)
from src.losses.response_loss import response_loss
from src.models.adapters import FeatureAdapters


def test_fixed_hybrid_loss_matches_equal_weight_formula():
    ce = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    lr = torch.tensor([6.0, 3.0, 9.0], dtype=torch.float64)
    lf = torch.tensor([0.6, 0.9, 1.5], dtype=torch.float64)
    la = torch.tensor([0.3, 0.6, 0.9], dtype=torch.float64)

    actual = fixed_hybrid_loss(ce, lr, lf, la, lambda_kd=0.5)
    expected = (ce + 0.5 * (lr + lf + la) / 3.0).mean()

    assert actual.ndim == 0
    torch.testing.assert_close(actual, expected)


def test_fixed_hybrid_loss_supports_custom_weights_and_zero_lambda():
    ce = torch.tensor([1.5, 2.5], dtype=torch.float64)
    lr = torch.tensor([10.0, 20.0], dtype=torch.float64)
    lf = torch.tensor([2.0, 4.0], dtype=torch.float64)
    la = torch.tensor([0.4, 0.8], dtype=torch.float64)

    weighted = fixed_hybrid_loss(ce, lr, lf, la, lambda_kd=2.0, weights=(0.5, 0.3, 0.2))
    expected_weighted = (ce + 2.0 * (0.5 * lr + 0.3 * lf + 0.2 * la)).mean()
    torch.testing.assert_close(weighted, expected_weighted)

    no_kd = fixed_hybrid_loss(ce, lr, lf, la, lambda_kd=0.0)
    torch.testing.assert_close(no_kd, ce.mean())


def test_fixed_hybrid_loss_backpropagates_through_all_three_kd_terms_and_adapters():
    torch.manual_seed(42)
    adapters = FeatureAdapters()
    student_logits = torch.randn(4, 10, requires_grad=True)
    teacher_logits = torch.randn(4, 10, requires_grad=True)
    labels = torch.tensor([0, 3, 5, 9])
    student_features = {
        "stage2": torch.randn(4, 32, 8, 8, requires_grad=True),
        "stage3": torch.randn(4, 96, 4, 4, requires_grad=True),
    }
    teacher_features = {
        "stage2": torch.randn(4, 128, 8, 8, requires_grad=True),
        "stage3": torch.randn(4, 256, 4, 4, requires_grad=True),
    }

    ce = F.cross_entropy(student_logits, labels, reduction="none")
    lr = response_loss(student_logits, teacher_logits, temperature=4.0)
    lf = feature_loss(student_features, teacher_features, adapters)
    la = attention_loss(student_features, teacher_features)

    total = fixed_hybrid_loss(ce, lr, lf, la, lambda_kd=1.0)
    total.backward()

    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()
    assert student_logits.grad.abs().sum() > 0
    assert teacher_logits.grad is None

    for stage in ("stage2", "stage3"):
        assert student_features[stage].grad is not None
        assert torch.isfinite(student_features[stage].grad).all()
        assert student_features[stage].grad.abs().sum() > 0
        assert teacher_features[stage].grad is None

    for param in adapters.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


@pytest.mark.parametrize("lambda_kd", [-0.1, float("inf"), float("nan")])
def test_fixed_hybrid_loss_rejects_invalid_lambda(lambda_kd):
    ones = torch.ones(2)
    with pytest.raises(ValueError, match="non-negative and finite"):
        fixed_hybrid_loss(ones, ones, ones, ones, lambda_kd=lambda_kd)


@pytest.mark.parametrize(
    "weights,pattern",
    [
        ((0.5, 0.5), "three values"),
        ((-0.2, 0.6, 0.6), "non-negative and finite"),
        ((float("nan"), 0.5, 0.5), "non-negative and finite"),
        ((0.4, 0.4, 0.4), "sum to 1.0"),
    ],
)
def test_fixed_hybrid_loss_rejects_invalid_weights(weights, pattern):
    ones = torch.ones(2)
    with pytest.raises(ValueError, match=pattern):
        fixed_hybrid_loss(ones, ones, ones, ones, weights=weights)


def test_fixed_hybrid_loss_rejects_mismatched_or_non_1d_shapes():
    with pytest.raises(ValueError, match="share 1D shape"):
        fixed_hybrid_loss(torch.ones(2, 1), torch.ones(2, 1), torch.ones(2, 1), torch.ones(2, 1))

    with pytest.raises(ValueError, match="share 1D shape"):
        fixed_hybrid_loss(torch.ones(4), torch.ones(1), torch.ones(4), torch.ones(4))


def test_teacher_confidence_matches_normalized_shannon_entropy():
    probs = torch.tensor(
        [
            [0.25, 0.25, 0.25, 0.25],  # maximum entropy -> confidence 0.0
            [0.97, 0.01, 0.01, 0.01],  # sharp distribution -> high confidence
            [0.50, 0.50, 1e-12, 1e-12],  # 2-way tie in 4 classes -> H = log(2), H_n = 0.5, c = 0.5
        ],
        dtype=torch.float64,
    )
    logits = probs.log()
    actual = teacher_confidence(logits)

    expected_sharp = 1.0 - (-(0.97 * math.log(0.97) + 3 * 0.01 * math.log(0.01))) / math.log(4)
    expected = torch.tensor([0.0, expected_sharp, 0.5], dtype=torch.float64)

    assert actual.shape == (3,)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


def test_teacher_confidence_handles_extreme_one_hot_logits_without_nan():
    logits = torch.zeros(2, 100, dtype=torch.float64)
    logits[0, 7] = 100.0  # essentially certain -> confidence 1.0
    # logits[1] stays uniform -> confidence 0.0

    confidence = teacher_confidence(logits)
    assert torch.isfinite(confidence).all()
    torch.testing.assert_close(confidence, torch.tensor([1.0, 0.0], dtype=torch.float64), atol=1e-6, rtol=0)


def test_dynamic_weights_sum_to_one_and_track_teacher_confidence():
    torch.manual_seed(42)
    random_logits = torch.randn(16, 100)
    wr, wf, wa = dynamic_weights(random_logits)

    assert wr.shape == wf.shape == wa.shape == (16,)
    torch.testing.assert_close(wr + wf + wa, torch.ones(16), atol=1e-6, rtol=0)
    torch.testing.assert_close(wf, wa)
    assert ((wr >= 0.2 - 1e-6) & (wr <= 0.8 + 1e-6)).all()
    assert ((wf >= 0.1 - 1e-6) & (wf <= 0.4 + 1e-6)).all()

    # Extreme confidence (c=1) vs uniform uncertainty (c=0) with default and custom bounds.
    extremes = torch.zeros(2, 100, dtype=torch.float64)
    extremes[0, 0] = 100.0
    wr_e, wf_e, wa_e = dynamic_weights(extremes)
    torch.testing.assert_close(wr_e, torch.tensor([0.8, 0.2], dtype=torch.float64), atol=1e-6, rtol=0)
    torch.testing.assert_close(wf_e, torch.tensor([0.1, 0.4], dtype=torch.float64), atol=1e-6, rtol=0)
    torch.testing.assert_close(wa_e, torch.tensor([0.1, 0.4], dtype=torch.float64), atol=1e-6, rtol=0)

    wr_c, wf_c, wa_c = dynamic_weights(extremes, response_min=0.1, response_max=0.9)
    torch.testing.assert_close(wr_c, torch.tensor([0.9, 0.1], dtype=torch.float64), atol=1e-6, rtol=0)
    torch.testing.assert_close(wf_c, torch.tensor([0.05, 0.45], dtype=torch.float64), atol=1e-6, rtol=0)
    torch.testing.assert_close(wa_c, wf_c)


def test_dynamic_hybrid_loss_applies_different_weights_per_image():
    # Image 0: certain teacher (c=1) -> (0.8, 0.1, 0.1)
    # Image 1: uniform teacher (c=0) -> (0.2, 0.4, 0.4)
    teacher_logits = torch.zeros(2, 100, dtype=torch.float64)
    teacher_logits[0, 3] = 100.0

    ce = torch.tensor([1.0, 2.0], dtype=torch.float64)
    lr = torch.tensor([10.0, 20.0], dtype=torch.float64)
    lf = torch.tensor([2.0, 4.0], dtype=torch.float64)
    la = torch.tensor([1.0, 3.0], dtype=torch.float64)

    actual = dynamic_hybrid_loss(ce, lr, lf, la, teacher_logits, lambda_kd=0.5)
    expected_img0 = 1.0 + 0.5 * (0.8 * 10.0 + 0.1 * 2.0 + 0.1 * 1.0)
    expected_img1 = 2.0 + 0.5 * (0.2 * 20.0 + 0.4 * 4.0 + 0.4 * 3.0)
    expected = torch.tensor((expected_img0 + expected_img1) / 2.0, dtype=torch.float64)

    assert actual.ndim == 0
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


def test_dynamic_hybrid_loss_backpropagates_only_to_student_and_adapters():
    torch.manual_seed(42)
    adapters = FeatureAdapters()
    student_logits = torch.randn(4, 10, requires_grad=True)
    teacher_logits = torch.randn(4, 10, requires_grad=True)
    labels = torch.tensor([1, 2, 4, 8])
    student_features = {
        "stage2": torch.randn(4, 32, 8, 8, requires_grad=True),
        "stage3": torch.randn(4, 96, 4, 4, requires_grad=True),
    }
    teacher_features = {
        "stage2": torch.randn(4, 128, 8, 8, requires_grad=True),
        "stage3": torch.randn(4, 256, 4, 4, requires_grad=True),
    }

    ce = F.cross_entropy(student_logits, labels, reduction="none")
    lr = response_loss(student_logits, teacher_logits, temperature=4.0)
    lf = feature_loss(student_features, teacher_features, adapters)
    la = attention_loss(student_features, teacher_features)

    total = dynamic_hybrid_loss(ce, lr, lf, la, teacher_logits, lambda_kd=1.0)
    total.backward()

    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()
    assert student_logits.grad.abs().sum() > 0
    assert teacher_logits.grad is None

    for stage in ("stage2", "stage3"):
        assert student_features[stage].grad is not None
        assert torch.isfinite(student_features[stage].grad).all()
        assert student_features[stage].grad.abs().sum() > 0
        assert teacher_features[stage].grad is None

    for param in adapters.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


def test_dynamic_hybrid_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="at least 2 classes"):
        teacher_confidence(torch.zeros(2, 1))
    with pytest.raises(ValueError, match="at least 2 classes"):
        teacher_confidence(torch.zeros(4))

    logits = torch.zeros(2, 10)
    with pytest.raises(ValueError, match="must be finite"):
        dynamic_weights(logits, response_min=float("nan"))
    with pytest.raises(ValueError, match="0.0 <= response_min <= response_max <= 1.0"):
        dynamic_weights(logits, response_min=0.7, response_max=0.3)
    with pytest.raises(ValueError, match="0.0 <= response_min <= response_max <= 1.0"):
        dynamic_weights(logits, response_min=-0.1, response_max=0.8)
    with pytest.raises(ValueError, match="0.0 <= response_min <= response_max <= 1.0"):
        dynamic_weights(logits, response_min=0.2, response_max=1.1)

    ones = torch.ones(3)
    with pytest.raises(ValueError, match="batch size must match"):
        dynamic_hybrid_loss(ones, ones, ones, ones, torch.zeros(2, 10))
    with pytest.raises(ValueError, match="non-negative and finite"):
        dynamic_hybrid_loss(ones, ones, ones, ones, torch.zeros(3, 10), lambda_kd=-1.0)
