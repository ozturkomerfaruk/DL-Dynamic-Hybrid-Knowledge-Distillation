import pytest
import torch
from torch import nn

from src.losses.feature_loss import feature_loss
from src.models.adapters import FeatureAdapters


def _identity_adapters(channels: int) -> FeatureAdapters:
    adapters = FeatureAdapters({"stage2": (channels, channels), "stage3": (channels, channels)})
    with torch.no_grad():
        for conv in adapters.adapters.values():
            conv.weight.zero_()
            for idx in range(channels):
                conv.weight[idx, idx, 0, 0] = 1.0
    return adapters


def test_feature_adapters_project_student_channels_and_preserve_spatial_size():
    adapters = FeatureAdapters()
    student_features = {
        "stage2": torch.randn(4, 32, 8, 8),
        "stage3": torch.randn(4, 96, 4, 4),
    }

    projected = adapters(student_features)

    assert projected["stage2"].shape == (4, 128, 8, 8)
    assert projected["stage3"].shape == (4, 256, 4, 4)
    assert adapters.adapters["stage2"].bias is None
    assert adapters.adapters["stage3"].bias is None
    assert sum(p.numel() for p in adapters.parameters()) == 32 * 128 + 96 * 256


def test_feature_loss_matches_analytical_spatial_cosine_distance():
    adapters = _identity_adapters(channels=2).double()
    # Batch size 2, 2 channels, 2x1 spatial grid for stage2 and 1x1 for stage3.
    # Image 0: stage2 has identical (cos=1 -> 0) and orthogonal (cos=0 -> 1) -> mean 0.5;
    #          stage3 has opposite (cos=-1 -> 2) -> overall mean (0.5 + 2.0) / 2 = 1.25.
    # Image 1: stage2 has two positive scaled vectors (cos=1 -> 0) -> mean 0.0;
    #          stage3 has orthogonal (cos=0 -> 1) -> overall mean (0.0 + 1.0) / 2 = 0.5.
    student = {
        "stage2": torch.tensor(
            [
                [[[1.0], [0.0]], [[0.0], [1.0]]],
                [[[3.0], [0.0]], [[0.0], [5.0]]],
            ],
            dtype=torch.float64,
        ),
        "stage3": torch.tensor(
            [
                [[[-2.0]], [[0.0]]],
                [[[0.0]], [[4.0]]],
            ],
            dtype=torch.float64,
        ),
    }
    teacher = {
        "stage2": torch.tensor(
            [
                [[[1.0], [1.0]], [[0.0], [0.0]]],
                [[[1.0], [0.0]], [[0.0], [1.0]]],
            ],
            dtype=torch.float64,
        ),
        "stage3": torch.tensor(
            [
                [[[1.0]], [[0.0]]],
                [[[1.0]], [[0.0]]],
            ],
            dtype=torch.float64,
        ),
    }

    actual = feature_loss(student, teacher, adapters)
    expected = torch.tensor([1.25, 0.5], dtype=torch.float64)

    assert actual.shape == (2,)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


def test_feature_loss_is_invariant_to_positive_scale_and_zero_for_identical_directions():
    adapters = _identity_adapters(channels=3).double()
    teacher = {
        "stage2": torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]], [[-1.0, 0.5]]]], dtype=torch.float64),
        "stage3": torch.tensor([[[[0.5]], [[-2.0]], [[1.5]]]], dtype=torch.float64),
    }
    scaled_student = {name: feat * 4.25 for name, feat in teacher.items()}

    loss = feature_loss(scaled_student, teacher, adapters)
    torch.testing.assert_close(loss, torch.zeros(1, dtype=torch.float64), atol=1e-6, rtol=0)


def test_feature_loss_supports_single_stage_selection():
    adapters = _identity_adapters(channels=2).double()
    student = {
        "stage2": torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float64),
        "stage3": torch.tensor([[[[-1.0]], [[0.0]]]], dtype=torch.float64),
    }
    teacher = {
        "stage2": torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float64),
        "stage3": torch.tensor([[[[1.0]], [[0.0]]]], dtype=torch.float64),
    }

    stage2_only = feature_loss(student, teacher, adapters, stages=("stage2",))
    stage3_only = feature_loss(student, teacher, adapters, stages=("stage3",))

    torch.testing.assert_close(stage2_only, torch.tensor([0.0], dtype=torch.float64), atol=1e-6, rtol=0)
    torch.testing.assert_close(stage3_only, torch.tensor([2.0], dtype=torch.float64), atol=1e-6, rtol=0)


def test_feature_loss_backpropagates_to_student_and_adapters_only():
    torch.manual_seed(42)
    adapters = FeatureAdapters()
    student = {
        "stage2": torch.randn(2, 32, 8, 8, requires_grad=True),
        "stage3": torch.randn(2, 96, 4, 4, requires_grad=True),
    }
    teacher = {
        "stage2": torch.randn(2, 128, 8, 8, requires_grad=True),
        "stage3": torch.randn(2, 256, 4, 4, requires_grad=True),
    }

    loss = feature_loss(student, teacher, adapters)
    assert loss.shape == (2,)
    loss.mean().backward()

    for stage in ("stage2", "stage3"):
        assert student[stage].grad is not None
        assert torch.isfinite(student[stage].grad).all()
        assert student[stage].grad.abs().sum() > 0
        assert teacher[stage].grad is None

    for param in adapters.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


def test_feature_adapters_rejects_invalid_configuration_and_unknown_stage():
    with pytest.raises(ValueError, match="must not be empty"):
        FeatureAdapters({})
    with pytest.raises(ValueError, match="must be positive"):
        FeatureAdapters({"stage2": (0, 128)})
    with pytest.raises(ValueError, match="unknown feature stages"):
        FeatureAdapters()({"stage4": torch.zeros(1, 32, 8, 8)})


def test_feature_loss_rejects_invalid_stages_and_mismatched_shapes():
    adapters = FeatureAdapters()
    valid_student = {
        "stage2": torch.zeros(2, 32, 8, 8),
        "stage3": torch.zeros(2, 96, 4, 4),
    }
    valid_teacher = {
        "stage2": torch.zeros(2, 128, 8, 8),
        "stage3": torch.zeros(2, 256, 4, 4),
    }

    with pytest.raises(ValueError, match="must not be empty"):
        feature_loss(valid_student, valid_teacher, adapters, stages=())

    with pytest.raises(ValueError, match="missing feature map"):
        feature_loss({"stage2": valid_student["stage2"]}, valid_teacher, adapters)

    broadcastable_teacher = {
        "stage2": torch.zeros(1, 128, 8, 8),
        "stage3": torch.zeros(2, 256, 4, 4),
    }
    with pytest.raises(ValueError, match="must share shape"):
        feature_loss(valid_student, broadcastable_teacher, adapters)

    spatial_mismatch_teacher = {
        "stage2": torch.zeros(2, 128, 4, 4),
        "stage3": torch.zeros(2, 256, 4, 4),
    }
    with pytest.raises(ValueError, match="must share shape"):
        feature_loss(valid_student, spatial_mismatch_teacher, adapters)

    class BadAdapter(nn.Module):
        def forward(self, features):
            return {name: feat.flatten(1) for name, feat in features.items()}

    with pytest.raises(ValueError, match="must share shape"):
        feature_loss(
            {"stage2": torch.zeros(2, 128, 8, 8), "stage3": torch.zeros(2, 256, 4, 4)},
            {"stage2": torch.zeros(2, 128 * 64), "stage3": torch.zeros(2, 256 * 16)},
            BadAdapter(),
        )
