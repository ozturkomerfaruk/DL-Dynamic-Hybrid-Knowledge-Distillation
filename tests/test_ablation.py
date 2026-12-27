import csv
import json
import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ablation import (
    build_ablation_specs,
    build_parser,
    compute_mean_dynamic_weights,
    run_ablation,
)
from src.models.teacher import TeacherModel
from src.trainer import save_checkpoint


def _synthetic_loaders() -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(42)
    train_x = torch.randn(4, 3, 64, 64, generator=generator)
    train_y = torch.tensor([0, 1, 2, 3])
    val_x = torch.randn(4, 3, 64, 64, generator=generator)
    val_y = torch.tensor([0, 1, 2, 3])
    return (
        DataLoader(TensorDataset(train_x, train_y), batch_size=2, shuffle=False),
        DataLoader(TensorDataset(val_x, val_y), batch_size=2, shuffle=False),
    )


def test_compute_mean_dynamic_weights_matches_analytical_average():
    class FixedLogitTeacher(nn.Module):
        def forward(self, batch):
            # batch encodes prebuilt teacher logits directly
            return batch, {}

    # Image 0: certain (c=1 -> wr=0.7), Image 1: uniform (c=0 -> wr=0.1)
    # Image 2: uniform (c=0 -> wr=0.1) -> mean c = 1/3, mean wr = 0.3, mean wf = mean wa = 0.35
    logits = torch.zeros(3, 100)
    logits[0, 5] = 100.0
    loader = DataLoader(TensorDataset(logits, torch.zeros(3, dtype=torch.long)), batch_size=2)

    stats = compute_mean_dynamic_weights(
        FixedLogitTeacher(), loader, torch.device("cpu"), response_min=0.1, response_max=0.7
    )

    assert stats["samples"] == 3
    assert stats["confidence_mean"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert stats["mean_weights"] == pytest.approx([0.3, 0.35, 0.35], abs=1e-5)
    assert math.isclose(sum(stats["mean_weights"]), 1.0, abs_tol=1e-9)


def test_build_ablation_specs_covers_pairwise_stages_and_mean_control():
    specs = build_ablation_specs((0.69, 0.155, 0.155))
    assert len(specs) == 6
    by_name = {s.run: s for s in specs}

    assert by_name["ablation_response_feature_seed42"].fixed_weights == (0.5, 0.5, 0.0)
    assert by_name["ablation_response_attention_seed42"].fixed_weights == (0.5, 0.0, 0.5)
    assert by_name["ablation_feature_attention_seed42"].fixed_weights == (0.0, 0.5, 0.5)
    assert by_name["ablation_feature_stage2_seed42"].stages == ("stage2",)
    assert by_name["ablation_feature_stage3_seed42"].stages == ("stage3",)
    assert by_name["ablation_feature_stage2_seed42"].lambda_kd == 2.0
    assert by_name["ablation_dynamic_mean_fixed_seed42"].fixed_weights == (0.69, 0.155, 0.155)


def test_run_ablation_executes_all_six_specs_and_skips_completed(tmp_path):
    teacher_path = tmp_path / "teacher_best.pth"
    save_checkpoint(TeacherModel(pretrained=False), teacher_path)

    parser = build_parser()
    cli = [
        "--epochs", "1",
        "--batch-size", "2",
        "--teacher-checkpoint", str(teacher_path),
        "--checkpoint-dir", str(tmp_path / "ckpts"),
        "--experiment-dir", str(tmp_path / "exps"),
        "--log-interval", "0",
        "--no-notify",
    ]
    first = run_ablation(parser.parse_args(cli), loaders=_synthetic_loaders(), device=torch.device("cpu"))
    assert first["runs_recorded"] == 6

    summary_path = tmp_path / "exps" / "summary.csv"
    weights_path = tmp_path / "exps" / "teacher_mean_weights.json"
    assert summary_path.exists()
    assert weights_path.exists()

    with summary_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    stats = json.loads(weights_path.read_text())
    assert stats["samples"] == 4
    assert sum(stats["mean_weights"]) == pytest.approx(1.0)

    # Re-running skips all 6 already-completed runs cleanly.
    second = run_ablation(parser.parse_args(cli), loaders=_synthetic_loaders(), device=torch.device("cpu"))
    assert second["runs_recorded"] == 6
