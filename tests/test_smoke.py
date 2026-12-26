"""End-to-end Phase 16 smoke tests covering all 10 verification checks."""

import csv
import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.losses import (
    TrainingMethod,
    attention_loss,
    dynamic_weights,
    feature_loss,
    response_loss,
)
from src.models.adapters import FeatureAdapters
from src.models.student import StudentModel
from src.models.teacher import TeacherModel
from src.trainer import save_checkpoint
from train import build_parser, resolve_run_config, run_experiment


def _synthetic_cifar_loaders(
    train_samples: int = 8,
    val_samples: int = 4,
    batch_size: int = 4,
) -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(42)
    train_x = torch.randn(train_samples, 3, 64, 64, generator=generator)
    train_y = torch.randint(0, 100, (train_samples,), generator=generator)
    val_x = torch.randn(val_samples, 3, 64, 64, generator=generator)
    val_y = torch.randint(0, 100, (val_samples,), generator=generator)
    return (
        DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=False),
        DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size, shuffle=False),
    )


def test_phase16_mathematical_and_architectural_invariants():
    torch.manual_seed(42)
    teacher = TeacherModel(pretrained=False).eval().requires_grad_(False)
    student = StudentModel().train()
    adapters = FeatureAdapters().train()
    images = torch.randn(4, 3, 64, 64)

    with torch.no_grad():
        t_logits, t_features = teacher(images)
    s_logits, s_features = student(images)

    # 1-3: Forward pass completes, logits shapes match, adapter shapes match teacher features.
    assert t_logits.shape == s_logits.shape == (4, 100)
    projected = adapters(s_features)
    assert projected["stage2"].shape == t_features["stage2"].shape == (4, 128, 8, 8)
    assert projected["stage3"].shape == t_features["stage3"].shape == (4, 256, 4, 4)

    # Identical logits yield ~0 response loss.
    zero_kd = response_loss(t_logits, t_logits, temperature=4.0)
    torch.testing.assert_close(zero_kd, torch.zeros(4), atol=1e-6, rtol=0)

    # 7-8: Attention loss computes cleanly and dynamic weights sum to 1.
    la = attention_loss(s_features, t_features)
    lf = feature_loss(s_features, t_features, adapters)
    lr = response_loss(s_logits, t_logits, temperature=4.0)
    wr, wf, wa = dynamic_weights(torch.randn(16, 100))
    assert la.shape == lf.shape == lr.shape == (4,)
    assert torch.isfinite(la).all() and torch.isfinite(lf).all() and torch.isfinite(lr).all()
    assert torch.allclose(wr + wf + wa, torch.ones(16), atol=1e-6)

    # 5-6: Backward updates Student + Adapters only; Teacher has no gradients.
    (lr.mean() + lf.mean() + la.mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in adapters.parameters())
    for parameter in teacher.parameters():
        assert parameter.grad is None


@pytest.mark.parametrize("method", list(TrainingMethod))
def test_phase16_two_epoch_smoke_run_all_methods(tmp_path, method):
    teacher_path = tmp_path / "teacher_best.pth"
    teacher_ref = TeacherModel(pretrained=False)
    save_checkpoint(teacher_ref, teacher_path)
    teacher_weights_before = torch.load(teacher_path, map_location="cpu", weights_only=True)

    parser = build_parser()
    cli = [
        "--method", method.value,
        "--run", f"smoke_{method.value}",
        "--epochs", "2",
        "--batch-size", "4",
        "--teacher-checkpoint", str(teacher_path),
        "--checkpoint-dir", str(tmp_path / "checkpoints"),
        "--experiment-dir", str(tmp_path / "experiments"),
        "--log-interval", "0",
    ]
    if method is TrainingMethod.TEACHER:
        cli.append("--no-teacher-pretrained")

    config = resolve_run_config(parser.parse_args(cli))
    summary = run_experiment(
        config,
        loaders=_synthetic_cifar_loaders(train_samples=8, val_samples=4, batch_size=4),
        device=torch.device("cpu"),
        verify_best_checkpoint=True,
    )

    # 4, 9, 10: Finite metrics, 2 epochs completed, best checkpoint saved & verified, validation done.
    assert summary["epochs_completed"] == 2
    assert math.isfinite(summary["best_val_loss"])
    assert 0.0 <= summary["best_val_accuracy"] <= 1.0

    ckpt_path = tmp_path / "checkpoints" / f"smoke_{method.value}.pth"
    history_path = tmp_path / "experiments" / f"smoke_{method.value}" / "history.csv"
    assert ckpt_path.exists()
    assert history_path.exists()

    with history_path.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == [1, 2]
    assert all(math.isfinite(float(r["train_loss"])) and math.isfinite(float(r["val_loss"])) for r in rows)

    # Frozen teacher checkpoint on disk remains completely untouched.
    teacher_weights_after = torch.load(teacher_path, map_location="cpu", weights_only=True)
    for k in teacher_weights_before:
        assert torch.equal(teacher_weights_before[k], teacher_weights_after[k])
