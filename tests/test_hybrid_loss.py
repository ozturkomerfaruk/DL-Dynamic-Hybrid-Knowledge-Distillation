import pytest
import torch
from torch.nn import functional as F

from src.losses.attention_loss import attention_loss
from src.losses.feature_loss import feature_loss
from src.losses.hybrid_loss import fixed_hybrid_loss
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
