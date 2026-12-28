import csv
import json
import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from multiseed import aggregate_seed_stats, build_parser, run_multiseed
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


def test_aggregate_seed_stats_computes_sample_mean_and_std():
    rows = [
        {"experiment": "E3", "method": "feature", "seed": 42, "best_val_accuracy": "0.58", "best_val_loss": "1.55"},
        {"experiment": "E3", "method": "feature", "seed": 123, "best_val_accuracy": "0.60", "best_val_loss": "1.50"},
        {"experiment": "E3", "method": "feature", "seed": 456, "best_val_accuracy": "0.56", "best_val_loss": "1.60"},
    ]
    stats = aggregate_seed_stats(rows)
    feature = stats["feature"]

    assert feature["seeds"] == [42, 123, 456]
    assert feature["count"] == 3
    assert feature["val_accuracy_mean"] == pytest.approx(0.58)
    assert feature["val_accuracy_std"] == pytest.approx(0.02)
    assert feature["val_loss_mean"] == pytest.approx(1.55)
    assert feature["val_loss_std"] == pytest.approx(0.05)


def test_run_multiseed_trains_all_six_students_and_skips_completed(tmp_path):
    teacher_path = tmp_path / "teacher_best.pth"
    save_checkpoint(TeacherModel(pretrained=False), teacher_path)

    parser = build_parser()
    cli = [
        "--seeds", "123",
        "--epochs", "1",
        "--batch-size", "2",
        "--teacher-checkpoint", str(teacher_path),
        "--checkpoint-dir", str(tmp_path / "ckpts"),
        "--experiment-dir", str(tmp_path / "exps"),
        "--summary-dir", str(tmp_path / "exps" / "multiseed"),
        "--log-interval", "0",
        "--no-notify",
    ]
    first = run_multiseed(parser.parse_args(cli), loaders=_synthetic_loaders(), device=torch.device("cpu"))
    assert first["rows_recorded"] == 6

    summary_path = tmp_path / "exps" / "multiseed" / "summary.csv"
    stats_path = tmp_path / "exps" / "multiseed" / "validation_stats.json"
    assert summary_path.exists()
    assert stats_path.exists()

    with summary_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert {r["method"] for r in rows} == {
        "baseline", "response", "feature", "attention", "hybrid_fixed", "hybrid_dynamic"
    }
    stats = json.loads(stats_path.read_text())
    assert set(stats) == {"baseline", "response", "feature", "attention", "hybrid_fixed", "hybrid_dynamic"}
    assert all(math.isfinite(s["val_accuracy_mean"]) for s in stats.values())

    # Re-running the same seed skips all 6 completed runs cleanly.
    second = run_multiseed(parser.parse_args(cli), loaders=_synthetic_loaders(), device=torch.device("cpu"))
    assert second["rows_recorded"] == 6
