import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.losses import (
    TrainingMethod,
    attention_loss,
    compute_loss,
    dynamic_hybrid_loss,
    feature_loss,
    fixed_hybrid_loss,
    response_loss,
)
from src.models.adapters import FeatureAdapters
from src.trainer import train_one_epoch, validate


class TinyBackbone(nn.Module):
    """Lightweight CNN returning logits and stage2/stage3 maps for fast trainer tests."""

    def __init__(self, c2: int, c3: int, num_classes: int = 5) -> None:
        super().__init__()
        self.conv2 = nn.Conv2d(3, c2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(c3)
        self.head = nn.Linear(c3, num_classes)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        stage2 = F.relu(self.bn2(self.conv2(images)))
        stage3 = F.relu(self.bn3(self.conv3(stage2)))
        pooled = F.adaptive_avg_pool2d(stage3, (1, 1)).flatten(1)
        return self.head(pooled), {"stage2": stage2, "stage3": stage3}


def test_training_method_metadata_covers_all_seven_experiments():
    assert [m.value for m in TrainingMethod] == [
        "teacher",
        "baseline",
        "response",
        "feature",
        "attention",
        "hybrid_fixed",
        "hybrid_dynamic",
    ]
    assert not TrainingMethod.TEACHER.uses_teacher
    assert not TrainingMethod.BASELINE.uses_teacher
    for kd_method in (
        TrainingMethod.RESPONSE,
        TrainingMethod.FEATURE,
        TrainingMethod.ATTENTION,
        TrainingMethod.HYBRID_FIXED,
        TrainingMethod.HYBRID_DYNAMIC,
    ):
        assert kd_method.uses_teacher

    assert not TrainingMethod.RESPONSE.uses_adapters
    assert not TrainingMethod.ATTENTION.uses_adapters
    for adapter_method in (
        TrainingMethod.FEATURE,
        TrainingMethod.HYBRID_FIXED,
        TrainingMethod.HYBRID_DYNAMIC,
    ):
        assert adapter_method.uses_adapters


def test_compute_loss_dispatches_all_seven_methods_accurately():
    torch.manual_seed(42)
    adapters = FeatureAdapters({"stage2": (4, 8), "stage3": (6, 12)})
    student_logits = torch.randn(4, 5)
    teacher_logits = torch.randn(4, 5)
    labels = torch.tensor([0, 2, 4, 1])
    student_features = {
        "stage2": torch.randn(4, 4, 4, 4),
        "stage3": torch.randn(4, 6, 2, 2),
    }
    teacher_features = {
        "stage2": torch.randn(4, 8, 4, 4),
        "stage3": torch.randn(4, 12, 2, 2),
    }

    ce = F.cross_entropy(student_logits, labels, reduction="none")
    lr = response_loss(student_logits, teacher_logits, temperature=3.0)
    lf = feature_loss(student_features, teacher_features, adapters)
    la = attention_loss(student_features, teacher_features)

    torch.testing.assert_close(
        compute_loss("teacher", student_logits, labels),
        ce.mean(),
    )
    torch.testing.assert_close(
        compute_loss(TrainingMethod.BASELINE, student_logits, labels),
        ce.mean(),
    )
    torch.testing.assert_close(
        compute_loss(
            "response",
            student_logits,
            labels,
            teacher_logits=teacher_logits,
            temperature=3.0,
            lambda_kd=0.5,
        ),
        (ce + 0.5 * lr).mean(),
    )
    torch.testing.assert_close(
        compute_loss(
            "feature",
            student_logits,
            labels,
            student_features=student_features,
            teacher_features=teacher_features,
            adapters=adapters,
            lambda_kd=0.7,
        ),
        (ce + 0.7 * lf).mean(),
    )
    torch.testing.assert_close(
        compute_loss(
            "attention",
            student_logits,
            labels,
            student_features=student_features,
            teacher_features=teacher_features,
            lambda_kd=1.5,
        ),
        (ce + 1.5 * la).mean(),
    )
    torch.testing.assert_close(
        compute_loss(
            "hybrid_fixed",
            student_logits,
            labels,
            student_features=student_features,
            teacher_logits=teacher_logits,
            teacher_features=teacher_features,
            adapters=adapters,
            temperature=3.0,
            lambda_kd=0.8,
            fixed_weights=(0.5, 0.3, 0.2),
        ),
        fixed_hybrid_loss(ce, lr, lf, la, lambda_kd=0.8, weights=(0.5, 0.3, 0.2)),
    )
    torch.testing.assert_close(
        compute_loss(
            "hybrid_dynamic",
            student_logits,
            labels,
            student_features=student_features,
            teacher_logits=teacher_logits,
            teacher_features=teacher_features,
            adapters=adapters,
            temperature=3.0,
            lambda_kd=0.8,
            response_min=0.1,
            response_max=0.9,
        ),
        dynamic_hybrid_loss(
            ce, lr, lf, la, teacher_logits, lambda_kd=0.8, response_min=0.1, response_max=0.9
        ),
    )


def test_compute_loss_rejects_unknown_method_and_missing_inputs():
    logits = torch.zeros(2, 5)
    labels = torch.tensor([0, 1])

    with pytest.raises(ValueError, match="Unknown training method"):
        compute_loss("invalid", logits, labels)
    with pytest.raises(ValueError, match="non-negative and finite"):
        compute_loss("response", logits, labels, teacher_logits=logits, lambda_kd=-0.5)
    with pytest.raises(ValueError, match="requires teacher_logits"):
        compute_loss("response", logits, labels)
    with pytest.raises(ValueError, match="requires student_features"):
        compute_loss("feature", logits, labels)
    with pytest.raises(ValueError, match="requires student_features"):
        compute_loss("attention", logits, labels)
    with pytest.raises(ValueError, match="requires teacher_logits"):
        compute_loss("hybrid_fixed", logits, labels, teacher_logits=logits)


@pytest.mark.parametrize("method", list(TrainingMethod))
def test_train_one_epoch_runs_all_methods_and_keeps_teacher_frozen(method):
    torch.manual_seed(42)
    images = torch.randn(5, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 3, 4])
    loader = DataLoader(TensorDataset(images, labels), batch_size=2, shuffle=False)
    device = torch.device("cpu")

    if method is TrainingMethod.TEACHER:
        model = TinyBackbone(c2=8, c3=12)
        teacher = None
        adapters = None
    else:
        model = TinyBackbone(c2=4, c3=6)
        teacher = TinyBackbone(c2=8, c3=12).requires_grad_(False) if method.uses_teacher else None
        if teacher is not None:
            # Start teacher in train mode to ensure train_one_epoch switches it to eval().
            teacher.train()
        adapters = FeatureAdapters({"stage2": (4, 8), "stage3": (6, 12)}) if method.uses_adapters else None

    params = list(model.parameters()) + (list(adapters.parameters()) if adapters is not None else [])
    optimizer = torch.optim.AdamW(params, lr=1e-2)

    model_before = [p.detach().clone() for p in model.parameters()]
    teacher_before = {k: v.detach().clone() for k, v in teacher.state_dict().items()} if teacher is not None else None
    adapters_before = [p.detach().clone() for p in adapters.parameters()] if adapters is not None else None

    metrics = train_one_epoch(
        model=model,
        loader=loader,
        optimizer=optimizer,
        device=device,
        method=method,
        teacher=teacher,
        adapters=adapters,
    )

    assert set(metrics) == {"loss", "accuracy"}
    assert metrics["loss"] > 0 and torch.isfinite(torch.tensor(metrics["loss"]))
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert any(not torch.equal(before, p.detach()) for before, p in zip(model_before, model.parameters()))

    if teacher is not None and teacher_before is not None:
        assert not teacher.training
        assert all(p.grad is None for p in teacher.parameters())
        assert all(torch.equal(teacher_before[k], v.detach()) for k, v in teacher.state_dict().items())

    if adapters is not None and adapters_before is not None:
        assert all(not torch.equal(before, p.detach()) for before, p in zip(adapters_before, adapters.parameters()))


def test_train_one_epoch_validates_required_dependencies_and_non_empty_loader():
    model = TinyBackbone(c2=4, c3=6)
    teacher = TinyBackbone(c2=8, c3=12).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(torch.randn(2, 3, 8, 8), torch.tensor([0, 1])), batch_size=2)
    empty_loader = DataLoader(TensorDataset(torch.empty(0, 3, 8, 8), torch.empty(0, dtype=torch.long)), batch_size=2)
    device = torch.device("cpu")

    with pytest.raises(ValueError, match="requires a teacher"):
        train_one_epoch(model, loader, optimizer, device, method="response")
    with pytest.raises(ValueError, match="requires feature adapters"):
        train_one_epoch(model, loader, optimizer, device, method="feature", teacher=teacher)
    with pytest.raises(ValueError, match="at least one example"):
        train_one_epoch(model, empty_loader, optimizer, device, method="baseline")


def test_validate_computes_sample_weighted_cross_entropy_in_eval_no_grad_mode():
    class EvalCheckModel(nn.Module):
        def forward(self, logits):
            assert not self.training
            assert not torch.is_grad_enabled()
            return logits, {}

    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0], [0.0, 3.0]])
    labels = torch.tensor([0, 1, 0])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)

    result = validate(EvalCheckModel().train(), loader, torch.device("cpu"))

    assert result["loss"] == pytest.approx(F.cross_entropy(logits, labels).item())
    assert result["accuracy"] == pytest.approx(2 / 3)

    empty_loader = DataLoader(TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long)), batch_size=2)
    with pytest.raises(ValueError, match="at least one example"):
        validate(EvalCheckModel(), empty_loader, torch.device("cpu"))
