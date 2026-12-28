import csv
import json

import pytest

from src.reporting import aggregate_final_results, generate_all_reports


def _sample_efficiency() -> dict:
    return {
        "teacher": {"parameters": 21_335_972, "checkpoint_size_mb": 81.52},
        "student": {"parameters": 2_351_972, "checkpoint_size_mb": 9.20},
        "comparison": {"compression_ratio": 9.0715},
        "benchmarks": {
            "teacher": {
                "mps": {"batch_1": {"ms_per_image": 3.80}},
                "cpu": {"batch_1": {"ms_per_image": 8.00}},
            },
            "student": {
                "mps": {"batch_1": {"ms_per_image": 3.10}},
                "cpu": {"batch_1": {"ms_per_image": 3.62}},
            },
        },
    }


def _sample_per_run_rows() -> list[dict]:
    return [
        {
            "group": "main", "experiment": "E0", "method": "teacher", "seed": "42",
            "run": "teacher_best", "model_type": "teacher", "checkpoint": "c",
            "test_loss": "1.40", "accuracy": "0.80", "precision": "0.80",
            "recall": "0.80", "f1": "0.80", "top5_accuracy": "0.95", "num_samples": "10000",
        },
        {
            "group": "main", "experiment": "E1", "method": "baseline", "seed": "42",
            "run": "student_baseline_seed42", "model_type": "student", "checkpoint": "c",
            "test_loss": "1.60", "accuracy": "0.60", "precision": "0.60",
            "recall": "0.60", "f1": "0.60", "top5_accuracy": "0.84", "num_samples": "10000",
        },
        {
            "group": "main", "experiment": "E1", "method": "baseline", "seed": "123",
            "run": "baseline_seed123", "model_type": "student", "checkpoint": "c",
            "test_loss": "1.62", "accuracy": "0.60", "precision": "0.60",
            "recall": "0.60", "f1": "0.60", "top5_accuracy": "0.84", "num_samples": "10000",
        },
        {
            "group": "main", "experiment": "E3", "method": "feature", "seed": "42",
            "run": "feature_seed42", "model_type": "student", "checkpoint": "c",
            "test_loss": "1.50", "accuracy": "0.70", "precision": "0.70",
            "recall": "0.70", "f1": "0.70", "top5_accuracy": "0.86", "num_samples": "10000",
        },
        {
            "group": "main", "experiment": "E3", "method": "feature", "seed": "123",
            "run": "feature_seed123", "model_type": "student", "checkpoint": "c",
            "test_loss": "1.54", "accuracy": "0.74", "precision": "0.74",
            "recall": "0.74", "f1": "0.74", "top5_accuracy": "0.88", "num_samples": "10000",
        },
    ]


def test_aggregate_final_results_computes_mean_std_and_krr():
    summary, ablations = aggregate_final_results(_sample_per_run_rows(), _sample_efficiency())
    by_method = {row["method"]: row for row in summary}

    assert by_method["teacher"]["krr_pct"] is None
    assert by_method["baseline"]["krr_pct"] == pytest.approx(0.0)
    feat = by_method["feature"]
    assert feat["num_seeds"] == 2
    assert feat["accuracy_mean"] == pytest.approx(0.72)
    assert feat["accuracy_std"] == pytest.approx(0.02828427, rel=1e-4)
    # Teacher=0.80, Baseline=0.60, Feature mean=0.72 -> KRR = 60.0%
    assert feat["krr_pct"] == pytest.approx(60.0)
    assert len(ablations) == 2


def test_generate_all_reports_writes_tables_and_figures(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    per_run = _sample_per_run_rows()
    with (results_dir / "test_metrics_per_run.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_run[0].keys()))
        writer.writeheader()
        writer.writerows(per_run)
    (results_dir / "efficiency_metrics.json").write_text(json.dumps(_sample_efficiency()))

    out = generate_all_reports(
        results_dir=results_dir,
        experiment_dir=tmp_path / "experiments",
        data_root=tmp_path / "missing_data",
    )
    assert (results_dir / "final_results_summary.csv").exists()
    assert (results_dir / "final_results_summary.json").exists()
    assert (results_dir / "ablation_test_results.csv").exists()
    assert (results_dir / "figures" / "accuracy_comparison.png").exists()
    assert (results_dir / "figures" / "ablation_comparison.png").exists()
    assert len(out["figures"]) == 2
