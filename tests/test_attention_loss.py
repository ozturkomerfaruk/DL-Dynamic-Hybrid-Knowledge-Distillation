import pytest
import torch

from src.losses.attention_loss import attention_loss, attention_map


def test_attention_map_collapses_channels_and_l2_normalizes_spatial_grid():
    torch.manual_seed(42)
    student = torch.randn(4, 32, 8, 8)
    teacher = torch.randn(4, 128, 8, 8)

    s_map = attention_map(student)
    t_map = attention_map(teacher)

    assert s_map.shape == (4, 64)
    assert t_map.shape == (4, 64)
    assert (s_map >= 0).all()
    assert (t_map >= 0).all()
    torch.testing.assert_close(s_map.norm(p=2, dim=1), torch.ones(4), atol=1e-6, rtol=0)
    torch.testing.assert_close(t_map.norm(p=2, dim=1), torch.ones(4), atol=1e-6, rtol=0)

    # Invariant to non-zero scalar scaling (including sign) and channel duplication.
    torch.testing.assert_close(attention_map(-3.5 * student), s_map, atol=1e-6, rtol=0)
    torch.testing.assert_close(attention_map(student.repeat(1, 4, 1, 1)), s_map, atol=1e-6, rtol=0)


def test_attention_loss_matches_analytical_squared_l2_distance_across_different_channels():
    # Image 0:
    #   stage2 (2x2): student & teacher both peak at (0,0) -> normalized [1, 0, 0, 0] -> loss 0.0
    #   stage3 (1x2): student peaks at (0,0) [1, 0], teacher peaks at (0,1) [0, 1] -> loss 2.0
    #   mean = 1.0
    # Image 1:
    #   stage2 (2x2): student uniform [0.5, 0.5, 0.5, 0.5], teacher peak [1, 0, 0, 0] -> loss 1.0
    #   stage3 (1x2): student & teacher both uniform [1/sqrt(2), 1/sqrt(2)] -> loss 0.0
    #   mean = 0.5
    s2 = torch.zeros(2, 2, 2, 2, dtype=torch.float64)
    s2[0, :, 0, 0] = 2.0
    s2[1, :, :, :] = 1.0

    t2 = torch.zeros(2, 5, 2, 2, dtype=torch.float64)
    t2[0, :, 0, 0] = -3.0
    t2[1, :, 0, 0] = 4.0

    s3 = torch.zeros(2, 3, 1, 2, dtype=torch.float64)
    s3[0, :, 0, 0] = 1.5
    s3[1, :, :, :] = 2.0

    t3 = torch.zeros(2, 4, 1, 2, dtype=torch.float64)
    t3[0, :, 0, 1] = 2.5
    t3[1, :, :, :] = -0.5

    actual = attention_loss({"stage2": s2, "stage3": s3}, {"stage2": t2, "stage3": t3})
    expected = torch.tensor([1.0, 0.5], dtype=torch.float64)

    assert actual.shape == (2,)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


def test_identical_spatial_attention_has_zero_loss_without_adapters():
    torch.manual_seed(42)
    base_stage2 = torch.randn(2, 32, 8, 8, dtype=torch.float64)
    base_stage3 = torch.randn(2, 96, 4, 4, dtype=torch.float64)

    student = {"stage2": base_stage2, "stage3": base_stage3}
    teacher = {
        "stage2": -2.0 * base_stage2.repeat(1, 4, 1, 1),
        "stage3": 5.0 * torch.cat([base_stage3, base_stage3], dim=1),
    }

    loss = attention_loss(student, teacher)
    torch.testing.assert_close(loss, torch.zeros(2, dtype=torch.float64), atol=1e-12, rtol=0)


def test_attention_loss_supports_single_stage_selection():
    s2 = torch.zeros(1, 2, 1, 2, dtype=torch.float64)
    s2[0, :, 0, 0] = 1.0
    t2 = torch.zeros(1, 4, 1, 2, dtype=torch.float64)
    t2[0, :, 0, 0] = 1.0

    s3 = torch.zeros(1, 2, 1, 2, dtype=torch.float64)
    s3[0, :, 0, 0] = 1.0
    t3 = torch.zeros(1, 6, 1, 2, dtype=torch.float64)
    t3[0, :, 0, 1] = 1.0

    student = {"stage2": s2, "stage3": s3}
    teacher = {"stage2": t2, "stage3": t3}

    torch.testing.assert_close(
        attention_loss(student, teacher, stages=("stage2",)),
        torch.tensor([0.0], dtype=torch.float64),
        atol=1e-6,
        rtol=0,
    )
    torch.testing.assert_close(
        attention_loss(student, teacher, stages=("stage3",)),
        torch.tensor([2.0], dtype=torch.float64),
        atol=1e-6,
        rtol=0,
    )


def test_attention_loss_backpropagates_only_to_student():
    torch.manual_seed(42)
    student = {
        "stage2": torch.randn(2, 32, 8, 8, requires_grad=True),
        "stage3": torch.randn(2, 96, 4, 4, requires_grad=True),
    }
    teacher = {
        "stage2": torch.randn(2, 128, 8, 8, requires_grad=True),
        "stage3": torch.randn(2, 256, 4, 4, requires_grad=True),
    }

    loss = attention_loss(student, teacher)
    assert loss.shape == (2,)
    loss.mean().backward()

    for stage in ("stage2", "stage3"):
        assert student[stage].grad is not None
        assert torch.isfinite(student[stage].grad).all()
        assert student[stage].grad.abs().sum() > 0
        assert teacher[stage].grad is None


def test_attention_map_and_loss_reject_invalid_inputs():
    with pytest.raises(ValueError, match="must have shape"):
        attention_map(torch.zeros(2, 8, 8))

    valid_student = {
        "stage2": torch.zeros(2, 32, 8, 8),
        "stage3": torch.zeros(2, 96, 4, 4),
    }
    valid_teacher = {
        "stage2": torch.zeros(2, 128, 8, 8),
        "stage3": torch.zeros(2, 256, 4, 4),
    }

    with pytest.raises(ValueError, match="must not be empty"):
        attention_loss(valid_student, valid_teacher, stages=())

    with pytest.raises(ValueError, match="missing feature map"):
        attention_loss({"stage2": valid_student["stage2"]}, valid_teacher)

    with pytest.raises(ValueError, match="must have shape"):
        attention_loss(
            {"stage2": torch.zeros(2, 32, 64), "stage3": valid_student["stage3"]},
            valid_teacher,
        )

    with pytest.raises(ValueError, match="batch and spatial dimensions"):
        attention_loss(
            valid_student,
            {"stage2": torch.zeros(1, 128, 8, 8), "stage3": valid_teacher["stage3"]},
        )

    with pytest.raises(ValueError, match="batch and spatial dimensions"):
        attention_loss(
            valid_student,
            {"stage2": torch.zeros(2, 128, 4, 4), "stage3": valid_teacher["stage3"]},
        )

    with pytest.raises(ValueError, match="same batch size"):
        attention_loss(
            {"stage2": torch.zeros(2, 32, 8, 8), "stage3": torch.zeros(3, 96, 4, 4)},
            {"stage2": torch.zeros(2, 128, 8, 8), "stage3": torch.zeros(3, 256, 4, 4)},
        )
