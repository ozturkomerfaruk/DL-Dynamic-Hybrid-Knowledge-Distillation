"""Aggregate multi-seed test metrics, KRR, ablations, and generate Phase 21 figures."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from evaluate import load_cifar100_metadata
from src.dataset import DATA_ROOT
from src.metrics import knowledge_recovery_rate

ROOT = Path(__file__).resolve().parents[1]
MAIN_METHODS: tuple[tuple[str, str, str], ...] = (
    ("E0", "teacher", "Teacher (ResNet34)"),
    ("E1", "baseline", "Baseline"),
    ("E2", "response", "Response KD"),
    ("E3", "feature", "Feature KD"),
    ("E4", "attention", "Attention KD"),
    ("E5", "hybrid_fixed", "Fixed Hybrid"),
    ("E6", "hybrid_dynamic", "Dynamic Hybrid"),
)
ABLATION_ORDER: tuple[tuple[str, str, str], ...] = (
    ("Referans", "student_baseline_seed42", "Baseline (E1)"),
    ("Referans", "response_seed42", "Response KD (E2)"),
    ("Referans", "feature_seed42", "Feature KD s2+s3 (E3)"),
    ("Referans", "attention_seed42", "Attention KD (E4)"),
    ("İkili KD", "ablation_response_feature_seed42", "Response + Feature"),
    ("İkili KD", "ablation_response_attention_seed42", "Response + Attention"),
    ("İkili KD", "ablation_feature_attention_seed42", "Feature + Attention"),
    ("Aşama", "ablation_feature_stage2_seed42", "Feature (sadece stage2)"),
    ("Aşama", "ablation_feature_stage3_seed42", "Feature (sadece stage3)"),
    ("Kontrol", "hybrid_fixed_seed42", "Fixed Hybrid w=1/3 (E5)"),
    ("Kontrol", "hybrid_dynamic_seed42", "Dynamic Hybrid r=[0.1,0.7] (E6)"),
    ("Kontrol", "ablation_dynamic_mean_fixed_seed42", "Mean-Weight Fixed w=[0.70,0.15,0.15]"),
)
FINAL_CSV_FIELDS = (
    "experiment",
    "method",
    "label",
    "num_seeds",
    "accuracy_mean",
    "accuracy_std",
    "precision_mean",
    "precision_std",
    "recall_mean",
    "recall_std",
    "f1_mean",
    "f1_std",
    "top5_accuracy_mean",
    "top5_accuracy_std",
    "test_loss_mean",
    "test_loss_std",
    "delta_vs_baseline_pts",
    "krr_pct",
    "krr_paired_std_pct",
    "parameters",
    "checkpoint_size_mb",
    "compression_ratio",
    "mps_b1_ms",
    "cpu_b1_ms",
)


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        raise ValueError("Cannot compute mean/std of an empty sequence.")
    mean = sum(values) / n
    if n == 1:
        return float(mean), 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return float(mean), float(math.sqrt(var))


def aggregate_final_results(
    per_run_rows: Sequence[dict[str, Any]],
    efficiency: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate 3-seed main test metrics with KRR and build seed=42 ablation test table."""
    main_by_method: dict[str, list[dict[str, Any]]] = {}
    by_run: dict[str, dict[str, Any]] = {}
    for row in per_run_rows:
        by_run[row["run"]] = row
        if row["group"] == "main":
            main_by_method.setdefault(row["method"], []).append(row)

    if "teacher" not in main_by_method or "baseline" not in main_by_method:
        raise ValueError("per_run_rows must include both 'teacher' and 'baseline' main runs.")

    teacher_acc = float(main_by_method["teacher"][0]["accuracy"])
    baseline_rows = sorted(main_by_method["baseline"], key=lambda r: int(r["seed"]))
    baseline_by_seed = {int(r["seed"]): float(r["accuracy"]) for r in baseline_rows}
    baseline_acc_mean, _ = _mean_std([float(r["accuracy"]) for r in baseline_rows])

    teacher_eff = efficiency["teacher"]
    student_eff = efficiency["student"]
    cr = float(efficiency["comparison"]["compression_ratio"])
    t_mps_b1 = float(efficiency["benchmarks"]["teacher"].get("mps", efficiency["benchmarks"]["teacher"]["cpu"])["batch_1"]["ms_per_image"])
    t_cpu_b1 = float(efficiency["benchmarks"]["teacher"]["cpu"]["batch_1"]["ms_per_image"])
    s_mps_b1 = float(efficiency["benchmarks"]["student"].get("mps", efficiency["benchmarks"]["student"]["cpu"])["batch_1"]["ms_per_image"])
    s_cpu_b1 = float(efficiency["benchmarks"]["student"]["cpu"]["batch_1"]["ms_per_image"])

    summary_rows: list[dict[str, Any]] = []
    for exp_id, method, label in MAIN_METHODS:
        rows = sorted(main_by_method.get(method, []), key=lambda r: int(r["seed"]))
        if not rows:
            continue

        acc_mean, acc_std = _mean_std([float(r["accuracy"]) for r in rows])
        prec_mean, prec_std = _mean_std([float(r["precision"]) for r in rows])
        rec_mean, rec_std = _mean_std([float(r["recall"]) for r in rows])
        f1_mean, f1_std = _mean_std([float(r["f1"]) for r in rows])
        top5_mean, top5_std = _mean_std([float(r["top5_accuracy"]) for r in rows])
        loss_mean, loss_std = _mean_std([float(r["test_loss"]) for r in rows])

        is_teacher = method == "teacher"
        if is_teacher:
            delta_pts = None
            krr_pct = None
            krr_paired_std = None
        elif method == "baseline":
            delta_pts = 0.0
            krr_pct = 0.0
            krr_paired_std = 0.0
        else:
            delta_pts = (acc_mean - baseline_acc_mean) * 100.0
            krr_pct = knowledge_recovery_rate(acc_mean, baseline_acc_mean, teacher_acc)
            paired_krrs = [
                knowledge_recovery_rate(
                    float(r["accuracy"]), baseline_by_seed[int(r["seed"])], teacher_acc
                )
                for r in rows
                if int(r["seed"]) in baseline_by_seed
            ]
            _, krr_paired_std = _mean_std(paired_krrs) if paired_krrs else (krr_pct, 0.0)

        summary_rows.append(
            {
                "experiment": exp_id,
                "method": method,
                "label": label,
                "num_seeds": len(rows),
                "accuracy_mean": acc_mean,
                "accuracy_std": acc_std,
                "precision_mean": prec_mean,
                "precision_std": prec_std,
                "recall_mean": rec_mean,
                "recall_std": rec_std,
                "f1_mean": f1_mean,
                "f1_std": f1_std,
                "top5_accuracy_mean": top5_mean,
                "top5_accuracy_std": top5_std,
                "test_loss_mean": loss_mean,
                "test_loss_std": loss_std,
                "delta_vs_baseline_pts": delta_pts,
                "krr_pct": krr_pct,
                "krr_paired_std_pct": krr_paired_std,
                "parameters": int(teacher_eff["parameters"] if is_teacher else student_eff["parameters"]),
                "checkpoint_size_mb": float(
                    teacher_eff["checkpoint_size_mb"] if is_teacher else student_eff["checkpoint_size_mb"]
                ),
                "compression_ratio": 1.0 if is_teacher else cr,
                "mps_b1_ms": t_mps_b1 if is_teacher else s_mps_b1,
                "cpu_b1_ms": t_cpu_b1 if is_teacher else s_cpu_b1,
            }
        )

    baseline_seed42_acc = baseline_by_seed.get(42, baseline_acc_mean)
    ablation_rows: list[dict[str, Any]] = []
    for category, run_name, display in ABLATION_ORDER:
        row = by_run.get(run_name)
        if row is None:
            continue
        acc = float(row["accuracy"])
        ablation_rows.append(
            {
                "category": category,
                "run": run_name,
                "label": display,
                "accuracy": acc,
                "top5_accuracy": float(row["top5_accuracy"]),
                "f1": float(row["f1"]),
                "test_loss": float(row["test_loss"]),
                "delta_vs_baseline_pts": (acc - baseline_seed42_acc) * 100.0,
                "krr_pct": knowledge_recovery_rate(acc, baseline_seed42_acc, teacher_acc),
            }
        )

    return summary_rows, ablation_rows


def _coarse_confusion_matrix(
    fine_cm: np.ndarray,
    fine_to_coarse: dict[int, int],
    num_coarse: int = 20,
) -> np.ndarray:
    coarse_cm = np.zeros((num_coarse, num_coarse), dtype=np.int64)
    for true_f in range(fine_cm.shape[0]):
        tc = fine_to_coarse[true_f]
        for pred_f in range(fine_cm.shape[1]):
            pc = fine_to_coarse[pred_f]
            coarse_cm[tc, pc] += int(fine_cm[true_f, pred_f])
    return coarse_cm


def plot_accuracy_and_krr(
    summary_rows: Sequence[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot 3-seed Top-1 / Top-5 test accuracy (Mean ± Std) and KRR (%) for E1-E6."""
    teacher = next(r for r in summary_rows if r["method"] == "teacher")
    students = [r for r in summary_rows if r["method"] != "teacher"]
    kd_students = [r for r in students if r["method"] != "baseline"]

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: Top-1 and Top-5 Accuracy (Students + Teacher reference lines)
    ax = axes[0]
    labels = [r["label"] for r in students]
    x = np.arange(len(labels))
    width = 0.36
    top1_means = [r["accuracy_mean"] * 100.0 for r in students]
    top1_stds = [r["accuracy_std"] * 100.0 for r in students]
    top5_means = [r["top5_accuracy_mean"] * 100.0 for r in students]
    top5_stds = [r["top5_accuracy_std"] * 100.0 for r in students]

    bars1 = ax.bar(
        x - width / 2, top1_means, width, yerr=top1_stds, capsize=4,
        label="Top-1 Accuracy (%)", color="#2b6cb0", edgecolor="#1a365d", linewidth=0.8,
    )
    bars5 = ax.bar(
        x + width / 2, top5_means, width, yerr=top5_stds, capsize=4,
        label="Top-5 Accuracy (%)", color="#63b3ed", edgecolor="#2b6cb0", linewidth=0.8,
    )
    ax.axhline(
        teacher["accuracy_mean"] * 100.0, color="#c53030", linestyle="--", linewidth=1.4,
        label=f"Teacher Top-1 ({teacher['accuracy_mean']*100:.2f}%)",
    )
    ax.axhline(
        teacher["top5_accuracy_mean"] * 100.0, color="#dd6b20", linestyle=":", linewidth=1.4,
        label=f"Teacher Top-5 ({teacher['top5_accuracy_mean']*100:.2f}%)",
    )
    for bar, mean_v in zip(bars1, top1_means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean_v + 1.0, f"{mean_v:.2f}", ha="center", va="bottom", fontsize=8)
    for bar, mean_v in zip(bars5, top5_means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean_v + 1.0, f"{mean_v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(50, 102)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("CIFAR-100 Test Accuracy (3-Seed Mean ± Std)", pad=46)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.5, frameon=True)

    # Right panel: Knowledge Recovery Rate (KRR %)
    ax2 = axes[1]
    kd_labels = [r["label"] for r in kd_students]
    krr_vals = [float(r["krr_pct"]) for r in kd_students]
    krr_stds = [float(r["krr_paired_std_pct"]) for r in kd_students]
    y = np.arange(len(kd_labels))
    colors = ["#2f855a" if r["method"] == "feature" else "#4a5568" for r in kd_students]
    bars_krr = ax2.barh(
        y, krr_vals, xerr=krr_stds, capsize=4, color=colors, edgecolor="#1a202c", linewidth=0.8
    )
    ax2.axvline(0.0, color="#718096", linewidth=1.0)
    for bar, val, std in zip(bars_krr, krr_vals, krr_stds):
        ax2.text(
            val + std + 0.45,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}% (±{std:.2f})",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(kd_labels)
    ax2.invert_yaxis()
    max_right = max(v + s for v, s in zip(krr_vals, krr_stds))
    ax2.set_xlim(0, max_right + 6.2)
    ax2.set_xlabel("Knowledge Recovery Rate — KRR (%)")
    ax2.set_title("Teacher-Baseline Farkının Geri Kazanım Oranı", pad=12)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    experiment_dir: Path,
    output_path: Path,
) -> None:
    """Plot 30-epoch validation accuracy and validation CE curves for seed=42 E0-E6."""
    runs = (
        ("E0 Teacher (ResNet34)", experiment_dir / "E0" / "history.csv", "#c53030", "--"),
        ("E1 Baseline", experiment_dir / "E1" / "history.csv", "#4a5568", "-"),
        ("E2 Response KD", experiment_dir / "response_seed42" / "history.csv", "#d69e2e", "-"),
        ("E3 Feature KD", experiment_dir / "feature_seed42" / "history.csv", "#2f855a", "-"),
        ("E4 Attention KD", experiment_dir / "attention_seed42" / "history.csv", "#3182ce", "-"),
        ("E5 Fixed Hybrid", experiment_dir / "hybrid_fixed_seed42" / "history.csv", "#805ad5", "-"),
        ("E6 Dynamic Hybrid", experiment_dir / "hybrid_dynamic_seed42" / "history.csv", "#dd6b20", "-"),
    )

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    for label, path, color, style in runs:
        if not path.exists():
            continue
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        epochs = [int(r["epoch"]) for r in rows]
        val_acc = [float(r["val_accuracy"]) * 100.0 for r in rows]
        val_loss = [float(r["val_loss"]) for r in rows]
        lw = 2.2 if "Feature" in label or "Teacher" in label else 1.7
        axes[0].plot(epochs, val_acc, label=label, color=color, linestyle=style, linewidth=lw)
        axes[1].plot(epochs, val_loss, label=label, color=color, linestyle=style, linewidth=lw)

    axes[0].set_title("Doğrulama Top-1 Doğruluğu (seed=42, 30 Epoch)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].set_xlim(1, 30)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    axes[1].set_title("Doğrulama Cross-Entropy Kaybı (seed=42, 30 Epoch)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation CE Loss")
    axes[1].set_xlim(1, 30)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(
    ablation_rows: Sequence[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot seed=42 CIFAR-100 test Top-1 accuracy across ablation groups."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    palette = {
        "Referans": "#4a5568",
        "İkili KD": "#3182ce",
        "Aşama": "#2f855a",
        "Kontrol": "#dd6b20",
    }
    labels = [r["label"] for r in ablation_rows]
    accs = [r["accuracy"] * 100.0 for r in ablation_rows]
    colors = [palette.get(r["category"], "#718096") for r in ablation_rows]
    y = np.arange(len(labels))

    bars = ax.barh(y, accs, color=colors, edgecolor="#1a202c", linewidth=0.7)
    baseline_acc = next(r["accuracy"] * 100.0 for r in ablation_rows if r["run"] == "student_baseline_seed42")
    ax.axvline(baseline_acc, color="#c53030", linestyle="--", linewidth=1.2, label=f"Baseline ({baseline_acc:.2f}%)")

    for bar, row in zip(bars, ablation_rows):
        val = row["accuracy"] * 100.0
        ce = row["test_loss"]
        ax.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f}% (CE {ce:.2f})", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(54.5, max(accs) + 2.3)
    ax.set_xlabel("CIFAR-100 Test Top-1 Accuracy (%)")
    ax.set_title("Faz 18 Ablation ve Kontrol Modelleri — Test Kümesi Karşılaştırması (seed=42)")
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_coarse_confusion_matrices(
    cm_archive_path: Path,
    metadata: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot 2x2 normalized 20-superclass confusion matrices for Teacher, Baseline, Feature, Dynamic."""
    archive = np.load(cm_archive_path)
    fine_to_coarse = metadata["fine_to_coarse"]
    coarse_names = metadata["coarse_names"]
    selected = (
        ("teacher_best", "E0 Teacher (ResNet34)"),
        ("student_baseline_seed42", "E1 Baseline Student"),
        ("feature_seed42", "E3 Feature KD (seed=42)"),
        ("hybrid_dynamic_seed42", "E6 Dynamic Hybrid (seed=42)"),
    )

    sns.set_theme(style="white", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 15.0))
    short_names = [name.replace("_", " ") for name in coarse_names]

    for ax, (key, title) in zip(axes.ravel(), selected):
        fine_cm = archive[key]
        coarse_cm = _coarse_confusion_matrix(fine_cm, fine_to_coarse, num_coarse=len(coarse_names))
        row_sums = coarse_cm.sum(axis=1, keepdims=True)
        norm_cm = np.divide(coarse_cm, row_sums, out=np.zeros_like(coarse_cm, dtype=np.float64), where=row_sums > 0)
        coarse_acc = np.trace(coarse_cm) / coarse_cm.sum() * 100.0
        fine_acc = np.trace(fine_cm) / fine_cm.sum() * 100.0

        sns.heatmap(
            norm_cm,
            ax=ax,
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            square=True,
            cbar=True,
            cbar_kws={"shrink": 0.78},
            xticklabels=short_names,
            yticklabels=short_names,
        )
        ax.set_title(f"{title}\nFine Top-1: {fine_acc:.2f}% | 20-Superclass: {coarse_acc:.2f}%", fontsize=11, pad=8)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=7.5)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7.5)
        ax.set_xlabel("Predicted Superclass", labelpad=6)
        ax.set_ylabel("True Superclass", labelpad=6)

    fig.tight_layout(h_pad=2.8, w_pad=2.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_all_reports(
    *,
    results_dir: Path = ROOT / "results",
    experiment_dir: Path = ROOT / "experiments",
    data_root: Path = DATA_ROOT,
) -> dict[str, Any]:
    """Build Phase 21 final tables (CSV/JSON) and publication figures."""
    per_run_path = results_dir / "test_metrics_per_run.csv"
    eff_path = results_dir / "efficiency_metrics.json"
    with per_run_path.open(newline="") as f:
        per_run_rows = list(csv.DictReader(f))
    efficiency = json.loads(eff_path.read_text())

    summary_rows, ablation_rows = aggregate_final_results(per_run_rows, efficiency)

    # Save final_results_summary.csv
    final_csv = results_dir / "final_results_summary.csv"
    with final_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FINAL_CSV_FIELDS)
        writer.writeheader()
        for row in summary_rows:
            formatted = dict(row)
            for key in (
                "accuracy_mean", "accuracy_std", "precision_mean", "precision_std",
                "recall_mean", "recall_std", "f1_mean", "f1_std",
                "top5_accuracy_mean", "top5_accuracy_std", "test_loss_mean", "test_loss_std",
            ):
                formatted[key] = f"{row[key]:.6f}"
            formatted["delta_vs_baseline_pts"] = (
                "" if row["delta_vs_baseline_pts"] is None else f"{row['delta_vs_baseline_pts']:.4f}"
            )
            formatted["krr_pct"] = "" if row["krr_pct"] is None else f"{row['krr_pct']:.4f}"
            formatted["krr_paired_std_pct"] = (
                "" if row["krr_paired_std_pct"] is None else f"{row['krr_paired_std_pct']:.4f}"
            )
            formatted["checkpoint_size_mb"] = f"{row['checkpoint_size_mb']:.4f}"
            formatted["compression_ratio"] = f"{row['compression_ratio']:.4f}"
            formatted["mps_b1_ms"] = f"{row['mps_b1_ms']:.4f}"
            formatted["cpu_b1_ms"] = f"{row['cpu_b1_ms']:.4f}"
            writer.writerow(formatted)

    # Save final_results_summary.json
    final_json = results_dir / "final_results_summary.json"
    final_json.write_text(
        json.dumps({"main_summary": summary_rows, "ablation_seed42": ablation_rows}, indent=2) + "\n"
    )

    # Save ablation_test_results.csv
    ablation_csv = results_dir / "ablation_test_results.csv"
    ablation_fields = ("category", "run", "label", "accuracy", "top5_accuracy", "f1", "test_loss", "delta_vs_baseline_pts", "krr_pct")
    with ablation_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ablation_fields)
        writer.writeheader()
        for row in ablation_rows:
            writer.writerow(
                {
                    "category": row["category"],
                    "run": row["run"],
                    "label": row["label"],
                    "accuracy": f"{row['accuracy']:.6f}",
                    "top5_accuracy": f"{row['top5_accuracy']:.6f}",
                    "f1": f"{row['f1']:.6f}",
                    "test_loss": f"{row['test_loss']:.6f}",
                    "delta_vs_baseline_pts": f"{row['delta_vs_baseline_pts']:.4f}",
                    "krr_pct": f"{row['krr_pct']:.4f}",
                }
            )

    figures_dir = results_dir / "figures"
    generated_figures: list[str] = []

    acc_fig = figures_dir / "accuracy_comparison.png"
    plot_accuracy_and_krr(summary_rows, acc_fig)
    generated_figures.append(str(acc_fig))

    if (experiment_dir / "E0" / "history.csv").exists():
        curves_fig = figures_dir / "training_curves_seed42.png"
        plot_training_curves(experiment_dir, curves_fig)
        generated_figures.append(str(curves_fig))

    if ablation_rows:
        abl_fig = figures_dir / "ablation_comparison.png"
        plot_ablation_comparison(ablation_rows, abl_fig)
        generated_figures.append(str(abl_fig))

    cm_archive = experiment_dir / "test_eval" / "confusion_matrices.npz"
    metadata = load_cifar100_metadata(data_root)
    if cm_archive.exists() and metadata:
        cm_fig = figures_dir / "confusion_matrix_coarse.png"
        plot_coarse_confusion_matrices(cm_archive, metadata, cm_fig)
        generated_figures.append(str(cm_fig))

    for row in summary_rows:
        krr_str = "—" if row["krr_pct"] is None else f"{row['krr_pct']:+6.2f}%"
        print(
            f"{row['experiment']} {row['label']:20s} | "
            f"Top-1={row['accuracy_mean']*100:5.2f} ± {row['accuracy_std']*100:4.2f}% | "
            f"Top-5={row['top5_accuracy_mean']*100:5.2f} ± {row['top5_accuracy_std']*100:4.2f}% | "
            f"F1={row['f1_mean']:.4f} ± {row['f1_std']:.4f} | "
            f"CE={row['test_loss_mean']:.4f} | KRR={krr_str}",
            flush=True,
        )
    print(f"Saved tables & {len(generated_figures)} figures under {results_dir}", flush=True)
    return {
        "final_csv": str(final_csv),
        "final_json": str(final_json),
        "ablation_csv": str(ablation_csv),
        "figures": generated_figures,
        "summary_rows": summary_rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--experiment-dir", type=Path, default=ROOT / "experiments")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    generate_all_reports(results_dir=args.results_dir, experiment_dir=args.experiment_dir)


if __name__ == "__main__":
    main()
