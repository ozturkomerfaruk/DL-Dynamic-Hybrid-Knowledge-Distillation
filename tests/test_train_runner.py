import csv
import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.teacher import TeacherModel
from src.trainer import save_checkpoint
from train import build_parser, resolve_run_config, run_experiment


def _make_synthetic_loaders(batch_size: int = 2) -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(42)
    train_images = torch.randn(4, 3, 64, 64, generator=generator)
    train_labels = torch.tensor([0, 1, 2, 3])
    val_images = torch.randn(4, 3, 64, 64, generator=generator)
    val_labels = torch.tensor([0, 1, 2, 3])
    return (
        DataLoader(TensorDataset(train_images, train_labels), batch_size=batch_size, shuffle=False),
        DataLoader(TensorDataset(val_images, val_labels), batch_size=batch_size, shuffle=False),
    )


def _save_dummy_teacher(tmp_path) -> str:
    teacher_path = tmp_path / "dummy_teacher.pth"
    save_checkpoint(TeacherModel(pretrained=False), teacher_path)
    return str(teacher_path)


def test_resolve_run_config_loads_yaml_and_applies_cli_overrides():
    parser = build_parser()
    args = parser.parse_args([
        "--config", "configs/hybrid_dynamic.yaml",
        "--seed", "123",
        "--epochs", "5",
        "--response-min", "0.1",
        "--response-max", "0.9",
    ])
    config = resolve_run_config(args)

    assert config.method == "hybrid_dynamic"
    assert config.run == "E6_hybrid_dynamic_seed123"
    assert config.seed == 123
    assert config.epochs == 5
    assert config.temperature == 4.0
    assert config.lambda_kd == 1.0
    assert config.response_min == 0.1
    assert config.response_max == 0.9
    assert config.stages == ("stage2", "stage3")


def test_resolve_run_config_supports_guide_cli_without_yaml():
    parser = build_parser()
    args = parser.parse_args([
        "--method", "response",
        "--run", "response_seed42",
        "--temperature", "6",
        "--lambda-kd", "0.5",
    ])
    config = resolve_run_config(args)

    assert config.method == "response"
    assert config.run == "response_seed42"
    assert config.seed == 42
    assert config.epochs == 30
    assert config.temperature == 6.0
    assert config.lambda_kd == 0.5


def test_run_experiment_writes_artifacts_and_protects_existing_runs(tmp_path):
    teacher_ckpt = _save_dummy_teacher(tmp_path)
    parser = build_parser()
    args = parser.parse_args([
        "--method", "hybrid_dynamic",
        "--run", "dyn_unit",
        "--epochs", "1",
        "--batch-size", "2",
        "--teacher-checkpoint", teacher_ckpt,
        "--checkpoint-dir", str(tmp_path / "checkpoints"),
        "--experiment-dir", str(tmp_path / "experiments"),
        "--log-interval", "0",
    ])
    config = resolve_run_config(args)
    summary = run_experiment(config, loaders=_make_synthetic_loaders(), device=torch.device("cpu"))

    ckpt_path = tmp_path / "checkpoints" / "dyn_unit.pth"
    run_dir = tmp_path / "experiments" / "dyn_unit"
    assert ckpt_path.exists()
    assert (run_dir / "history.csv").exists()
    assert (run_dir / "config.json").exists()
    assert (run_dir / "last_state.pt").exists()
    assert summary["epochs_completed"] == 1
    assert summary["best_epoch"] == 1

    saved_cfg = json.loads((run_dir / "config.json").read_text())
    assert saved_cfg["method"] == "hybrid_dynamic"
    assert saved_cfg["run"] == "dyn_unit"

    # Re-running the same run name without --overwrite or --resume must fail safely.
    with pytest.raises(FileExistsError, match="already exist"):
        run_experiment(config, loaders=_make_synthetic_loaders(), device=torch.device("cpu"))


def test_run_experiment_resumes_from_last_state_including_adapters(tmp_path):
    teacher_ckpt = _save_dummy_teacher(tmp_path)
    parser = build_parser()
    common = [
        "--method", "hybrid_fixed",
        "--run", "fixed_resume",
        "--batch-size", "2",
        "--teacher-checkpoint", teacher_ckpt,
        "--checkpoint-dir", str(tmp_path / "checkpoints"),
        "--experiment-dir", str(tmp_path / "experiments"),
        "--log-interval", "0",
    ]

    cfg_part1 = resolve_run_config(parser.parse_args([*common, "--epochs", "1"]))
    run_experiment(cfg_part1, loaders=_make_synthetic_loaders(), device=torch.device("cpu"))

    cfg_part2 = resolve_run_config(parser.parse_args([*common, "--epochs", "2", "--resume"]))
    summary = run_experiment(cfg_part2, loaders=_make_synthetic_loaders(), device=torch.device("cpu"))

    assert summary["epochs_completed"] == 2
    with (tmp_path / "experiments" / "fixed_resume" / "history.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == [1, 2]
    assert float(rows[0]["lr"]) == pytest.approx(0.001)
    assert float(rows[1]["lr"]) == pytest.approx(0.0005)

    state = torch.load(tmp_path / "experiments" / "fixed_resume" / "last_state.pt", map_location="cpu", weights_only=False)
    assert state["epoch"] == 2
    assert state["adapters"] is not None
    assert set(state["adapters"].keys()) == {"adapters.stage2.weight", "adapters.stage3.weight"}


def test_student_methods_share_identical_initial_weights_for_same_seed(tmp_path):
    # Verify that StudentModel initialization happens before FeatureAdapters so baseline and
    # adapter-based methods start from identical weights at epoch 0 (with lr=0 equivalent check).
    teacher_ckpt = _save_dummy_teacher(tmp_path)
    parser = build_parser()

    def run_zero_step(method: str, run: str):
        cfg = resolve_run_config(parser.parse_args([
            "--method", method,
            "--run", run,
            "--seed", "42",
            "--epochs", "1",
            "--lr", "1e-12",
            "--batch-size", "2",
            "--teacher-checkpoint", teacher_ckpt,
            "--checkpoint-dir", str(tmp_path / "checkpoints"),
            "--experiment-dir", str(tmp_path / "experiments"),
            "--log-interval", "0",
        ]))
        run_experiment(cfg, loaders=_make_synthetic_loaders(), device=torch.device("cpu"))
        return torch.load(tmp_path / "checkpoints" / f"{run}.pth", map_location="cpu", weights_only=True)

    baseline_weights = run_zero_step("baseline", "init_baseline")
    dynamic_weights = run_zero_step("hybrid_dynamic", "init_dynamic")

    for name in baseline_weights:
        if baseline_weights[name].is_floating_point():
            torch.testing.assert_close(baseline_weights[name], dynamic_weights[name], atol=1e-6, rtol=1e-5)
