import pytest
import torch

from src.losses.response_loss import response_loss


def test_response_loss_matches_forward_kl_per_image():
    teacher_probs = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.7, 0.2]], dtype=torch.float64)
    student_probs = torch.tensor([[0.4, 0.3, 0.3], [0.5, 0.4, 0.1]], dtype=torch.float64)
    temperature = 2.5
    teacher_logits = temperature * teacher_probs.log()
    student_logits = temperature * student_probs.log()

    actual = response_loss(student_logits, teacher_logits, temperature)
    expected = temperature**2 * (teacher_probs * (teacher_probs / student_probs).log()).sum(dim=1)

    assert actual.shape == (2,)
    torch.testing.assert_close(actual, expected)


def test_identical_logits_have_zero_response_loss():
    logits = torch.tensor([[2.0, 0.0, -1.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    torch.testing.assert_close(response_loss(logits, logits), logits.new_zeros(2), atol=1e-12, rtol=0)


def test_response_loss_backpropagates_only_to_student():
    student = torch.tensor([[0.0, 1.0]], requires_grad=True)
    teacher = torch.tensor([[2.0, 0.0]], requires_grad=True)

    response_loss(student, teacher).mean().backward()

    assert student.grad is not None
    assert torch.isfinite(student.grad).all()
    assert student.grad.abs().sum() > 0
    assert teacher.grad is None


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf"), float("nan")])
def test_rejects_nonpositive_or_nonfinite_temperature(temperature):
    logits = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="positive and finite"):
        response_loss(logits, logits, temperature)


def test_rejects_broadcastable_but_different_shapes():
    with pytest.raises(ValueError, match="share shape"):
        response_loss(torch.zeros(2, 3), torch.zeros(1, 3))
