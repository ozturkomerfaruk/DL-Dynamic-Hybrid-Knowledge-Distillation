import csv
import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from hpo import build_parser, build_step_trials, run_hpo, select_best_trial, update_selected_hyperparams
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


def test_build_step_trials_uses_guide_search_space_and_propagates_winners():
    step1 = build_step_trials(1, {})
    assert [t.lr for t in step1] == [0.001, 0.0003]

    selected = {"lr": 0.0003}
    step2 = build_step_trials(2, selected)
    assert [(t.temperature, t.lambda_kd) for t in step2] == [
        (2.0, 0.5),
        (4.0, 1.0),
        (6.0, 0.25),
        (8.0, 2.0),
    ]
    assert all(t.lr == 0.0003 for t in step2)

    selected["response_temperature"] = 6.0
    selected["hybrid_fixed_lambda_kd"] = 0.5
    step5 = build_step_trials(5, selected)
    assert [(t.response_min, t.response_max) for t in step5] == [(0.2, 0.8), (0.1, 0.7), (0.3, 0.9)]
    assert all(t.temperature == 6.0 and t.lambda_kd == 0.5 and t.lr == 0.0003 for t in step5)


def test_select_best_trial_tie_breaks_by_lower_validation_loss():
    rows = [
        {"trial": "a", "method": "response", "best_val_accuracy": "0.50", "best_val_loss": "1.80", "temperature": "2.0", "lambda_kd": "0.5"},
        {"trial": "b", "method": "response", "best_val_accuracy": "0.50", "best_val_loss": "1.60", "temperature": "4.0", "lambda_kd": "1.0"},
    ]
    best = select_best_trial(rows, method="response")
    assert best["trial"] == "b"

    updated = update_selected_hyperparams({}, 2, rows)
    assert updated["response_temperature"] == 4.0
    assert updated["response_lambda_kd"] == 1.0


def test_run_hpo_executes_steps_writes_summary_and_skips_completed(tmp_path):
    teacher_path = tmp_path / "teacher_best.pth"
    save_checkpoint(TeacherModel(pretrained=False), teacher_path)

    parser = build_parser()
    cli = [
        "--steps", "1", "5",
        "--epochs", "1",
        "--batch-size", "2",
        "--teacher-checkpoint", str(teacher_path),
        "--checkpoint-dir", str(tmp_path / "ckpts"),
        "--experiment-dir", str(tmp_path / "exps"),
        "--log-interval", "0",
        "--no-notify",
    ]
    first = run_hpo(parser.parse_args(cli), loaders=_synthetic_loaders(), device=torch.device("cpu"))
    assert first["trials_recorded"] == 5  # 2 trials in step 1 + 3 trials in step 5

    summary_path = tmp_path / "exps" / "summary.csv"
    best_path = tmp_path / "exps" / "best_hyperparams.json"
    assert summary_path.exists()
    assert best_path.exists()

    with summary_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    selected = json.loads(best_path.read_text())
    assert selected["lr"] in (0.001, 0.0003)
    assert selected["dynamic_response_min"] in (0.1, 0.2, 0.3)

    # Re-running the same command must skip all already completed trials cleanly.
    second = run_hpo(parser.parse_args(cli), loaders=_synthetic_loaders(), device=torch.device("cpu"))
    assert second["trials_recorded"] == 5

    with pytest.raises(ValueError, match="Unsupported HPO step"):
        build_step_trials(6, {})
