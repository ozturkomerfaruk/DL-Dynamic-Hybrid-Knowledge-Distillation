import pytest
import torch

from src.metrics import (
    benchmark,
    benchmark_detailed,
    compression_ratio,
    count_parameters,
    knowledge_recovery_rate,
    model_size_mb,
    parameter_reduction_pct,
)
from src.models.student import StudentModel
from src.models.teacher import TeacherModel
from src.trainer import save_checkpoint


def test_parameter_counts_and_compression_ratio():
    teacher = TeacherModel(pretrained=False)
    student = StudentModel()
    t_params = count_parameters(teacher)
    s_params = count_parameters(student)

    assert t_params == 21_335_972
    assert s_params == 2_351_972
    assert compression_ratio(t_params, s_params) == pytest.approx(21_335_972 / 2_351_972)
    assert parameter_reduction_pct(t_params, s_params) == pytest.approx(88.9764947, rel=1e-5)

    teacher.requires_grad_(False)
    assert count_parameters(teacher, trainable_only=True) == 0


def test_knowledge_recovery_rate_formula_and_edge_cases():
    # Exact guide example: Teacher=80%, Baseline=60%, KD=72% -> 60.0%
    assert knowledge_recovery_rate(0.72, 0.60, 0.80) == pytest.approx(60.0)
    assert knowledge_recovery_rate(0.55, 0.60, 0.80) == pytest.approx(-25.0)
    assert knowledge_recovery_rate(0.85, 0.60, 0.80) == pytest.approx(125.0)
    with pytest.raises(ValueError, match="must differ"):
        knowledge_recovery_rate(0.70, 0.60, 0.60)


def test_model_size_mb_and_benchmarks(tmp_path):
    student = StudentModel()
    ckpt = tmp_path / "student.pth"
    save_checkpoint(student, ckpt)
    size_mb = model_size_mb(ckpt)
    assert 8.0 < size_mb < 11.0

    with pytest.raises(FileNotFoundError):
        model_size_mb(tmp_path / "missing.pth")

    ms = benchmark(student, torch.device("cpu"), iterations=3, warmup=1)
    assert ms > 0.0

    detailed = benchmark_detailed(student, torch.device("cpu"), iterations=3, warmup=1, batch_size=2)
    assert detailed["batch_size"] == 2
    assert detailed["mean_batch_ms"] > 0.0
    assert detailed["ms_per_image"] == pytest.approx(detailed["mean_batch_ms"] / 2.0)
    assert detailed["throughput_img_per_sec"] == pytest.approx(1000.0 / detailed["ms_per_image"])
