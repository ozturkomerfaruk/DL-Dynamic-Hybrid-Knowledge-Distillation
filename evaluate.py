"""Evaluate trained Teacher, multi-seed Student, and ablation checkpoints on CIFAR-100 test set."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from multiseed import STUDENT_EXPERIMENTS, resolve_existing_seed42_paths
from src.dataset import DATA_ROOT, make_loaders
from src.evaluator import evaluate, load_model_for_eval, summarize_confusion_matrix
from src.utils import get_device

ROOT = Path(__file__).resolve().parent
CSV_FIELDS = (
    "group",
    "experiment",
    "method",
    "seed",
    "run",
    "model_type",
    "checkpoint",
    "test_loss",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "top5_accuracy",
    "num_samples",
)
ABLATION_RUNS: tuple[tuple[str, str], ...] = (
    ("ablation_pairwise", "ablation_response_feature_seed42"),
    ("ablation_pairwise", "ablation_response_attention_seed42"),
    ("ablation_pairwise", "ablation_feature_attention_seed42"),
    ("ablation_stage", "ablation_feature_stage2_seed42"),
    ("ablation_stage", "ablation_feature_stage3_seed42"),
    ("ablation_control", "ablation_dynamic_mean_fixed_seed42"),
)


@dataclass(frozen=True)
class CheckpointSpec:
    """Metadata describing a checkpoint to evaluate on the CIFAR-100 test split."""

    group: str
    experiment: str
    method: str
    seed: int
    run: str
    model_type: str
    checkpoint: Path


def load_cifar100_metadata(data_root: Path = DATA_ROOT) -> dict[str, Any]:
    """Load official CIFAR-100 fine/coarse class names and test coarse labels."""
    base = data_root / "cifar-100-python"
    meta_path = base / "meta"
    test_path = base / "test"
    if not meta_path.exists() or not test_path.exists():
        return {}
    with meta_path.open("rb") as f:
        meta = pickle.load(f, encoding="bytes")
    with test_path.open("rb") as f:
        test_batch = pickle.load(f, encoding="bytes")

    fine_names = [name.decode("utf-8") for name in meta[b"fine_label_names"]]
    coarse_names = [name.decode("utf-8") for name in meta[b"coarse_label_names"]]
    fine_labels = test_batch[b"fine_labels"]
    coarse_labels = test_batch[b"coarse_labels"]
    fine_to_coarse: dict[int, int] = {}
    for fine_id, coarse_id in zip(fine_labels, coarse_labels):
        fine_to_coarse[int(fine_id)] = int(coarse_id)
    return {
        "fine_names": fine_names,
        "coarse_names": coarse_names,
        "fine_to_coarse": fine_to_coarse,
    }


def discover_project_checkpoints(
    *,
    checkpoint_dir: Path = ROOT / "checkpoints",
    experiment_dir: Path = ROOT / "experiments",
    seeds: Sequence[int] = (42, 123, 456),
    include_ablation: bool = True,
) -> list[CheckpointSpec]:
    """Collect Teacher, multi-seed Student (E1-E6), and Phase 18 ablation checkpoints."""
    specs: list[CheckpointSpec] = []

    teacher_ckpt = checkpoint_dir / "teacher_best.pth"
    if teacher_ckpt.exists():
        specs.append(
            CheckpointSpec(
                group="main",
                experiment="E0",
                method="teacher",
                seed=42,
                run="teacher_best",
                model_type="teacher",
                checkpoint=teacher_ckpt,
            )
        )

    for seed in seeds:
        for exp_id, method, _ in STUDENT_EXPERIMENTS:
            if seed == 42:
                ckpt, _ = resolve_existing_seed42_paths(
                    method, checkpoint_dir=checkpoint_dir, experiment_dir=experiment_dir
                )
            else:
                ckpt = checkpoint_dir / f"{method}_seed{seed}.pth"
            if ckpt.exists():
                specs.append(
                    CheckpointSpec(
                        group="main",
                        experiment=exp_id,
                        method=method,
                        seed=int(seed),
                        run=ckpt.stem,
                        model_type="student",
                        checkpoint=ckpt,
                    )
                )

    if include_ablation:
        ablation_dir = checkpoint_dir / "ablation"
        for group, run_name in ABLATION_RUNS:
            ckpt = ablation_dir / f"{run_name}.pth"
            if ckpt.exists():
                specs.append(
                    CheckpointSpec(
                        group=group,
                        experiment="Ablation",
                        method=run_name.replace("_seed42", ""),
                        seed=42,
                        run=run_name,
                        model_type="student",
                        checkpoint=ckpt,
                    )
                )

    return specs


def coarse_accuracy_from_cm(
    cm: np.ndarray,
    fine_to_coarse: dict[int, int],
) -> float:
    """Compute 20-superclass coarse accuracy from a 100x100 fine confusion matrix."""
    num_fine = cm.shape[0]
    fine_map = np.array([fine_to_coarse[i] for i in range(num_fine)], dtype=np.int64)
    same_coarse = fine_map[:, None] == fine_map[None, :]
    total = cm.sum()
    return float(cm[same_coarse].sum() / total) if total > 0 else 0.0


def evaluate_checkpoints(
    specs: Sequence[CheckpointSpec],
    loader: DataLoader,
    device: torch.device,
    *,
    results_dir: Path = ROOT / "results",
    cm_archive_path: Path | None = ROOT / "experiments" / "test_eval" / "confusion_matrices.npz",
    metadata: dict[str, Any] | None = None,
    num_classes: int = 100,
) -> list[dict[str, Any]]:
    """Evaluate every checkpoint in `specs` on `loader` and persist CSV/JSON/NPZ outputs."""
    if not specs:
        raise ValueError("No checkpoints provided for evaluation.")

    results_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    cm_store: dict[str, np.ndarray] = {}
    confusion_summary: dict[str, Any] = {}
    fine_names = metadata.get("fine_names") if metadata else None
    fine_to_coarse = metadata.get("fine_to_coarse") if metadata else None

    started_all = time.perf_counter()
    for idx, spec in enumerate(specs, start=1):
        t0 = time.perf_counter()
        model = load_model_for_eval(spec.model_type, spec.checkpoint, device)
        metrics = evaluate(model, loader, device, num_classes=num_classes)
        del model
        elapsed = time.perf_counter() - t0

        cm = metrics["confusion_matrix"]
        cm_store[spec.run] = cm

        row = {
            "group": spec.group,
            "experiment": spec.experiment,
            "method": spec.method,
            "seed": spec.seed,
            "run": spec.run,
            "model_type": spec.model_type,
            "checkpoint": str(spec.checkpoint.relative_to(ROOT))
            if spec.checkpoint.is_relative_to(ROOT)
            else str(spec.checkpoint),
            "test_loss": f"{metrics['loss']:.6f}",
            "accuracy": f"{metrics['accuracy']:.6f}",
            "precision": f"{metrics['precision']:.6f}",
            "recall": f"{metrics['recall']:.6f}",
            "f1": f"{metrics['f1']:.6f}",
            "top5_accuracy": f"{metrics['top5_accuracy']:.6f}",
            "num_samples": metrics["num_samples"],
        }
        rows.append(row)

        if spec.group == "main" and spec.seed == 42:
            entry = summarize_confusion_matrix(cm, class_names=fine_names, top_k_pairs=10)
            entry["experiment"] = spec.experiment
            entry["method"] = spec.method
            entry["accuracy"] = metrics["accuracy"]
            if fine_to_coarse and len(fine_to_coarse) == num_classes:
                entry["coarse_accuracy"] = coarse_accuracy_from_cm(cm, fine_to_coarse)
            confusion_summary[spec.run] = entry

        print(
            f"[{idx:02d}/{len(specs):02d}] {spec.experiment:8s} {spec.run:38s} | "
            f"Top-1={metrics['accuracy']:.2%} | Top-5={metrics['top5_accuracy']:.2%} | "
            f"Macro-F1={metrics['f1']:.4f} | CE={metrics['loss']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    csv_path = results_dir / "test_metrics_per_run.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    if confusion_summary:
        summary_path = results_dir / "test_confusion_summary.json"
        summary_path.write_text(json.dumps(confusion_summary, indent=2) + "\n")

    if cm_archive_path is not None:
        cm_archive_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cm_archive_path, **cm_store)

    total_sec = time.perf_counter() - started_all
    print(f"\nEvaluated {len(rows)} checkpoints in {total_sec:.1f}s -> {csv_path}", flush=True)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Evaluate a single checkpoint file instead of all project checkpoints.",
    )
    parser.add_argument(
        "--model-type",
        choices=("teacher", "student"),
        default="student",
        help="Architecture to instantiate when --checkpoint is specified.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 456],
        help="Seeds to include when discovering main Student checkpoints.",
    )
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--cm-archive",
        type=Path,
        default=ROOT / "experiments" / "test_eval" / "confusion_matrices.npz",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = get_device()
    _, _, test_loader = make_loaders(
        batch_size=args.batch_size,
        root=DATA_ROOT,
        download=not (DATA_ROOT / "cifar-100-python").exists(),
    )

    if args.checkpoint is not None:
        ckpt = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
        model = load_model_for_eval(args.model_type, ckpt, device)
        metrics = evaluate(model, test_loader, device)
        print(
            f"{ckpt.name} ({args.model_type}, device={device}, n={metrics['num_samples']})\n"
            f"  Top-1 Accuracy:  {metrics['accuracy']:.4%}\n"
            f"  Top-5 Accuracy:  {metrics['top5_accuracy']:.4%}\n"
            f"  Macro Precision: {metrics['precision']:.6f}\n"
            f"  Macro Recall:    {metrics['recall']:.6f}\n"
            f"  Macro F1:        {metrics['f1']:.6f}\n"
            f"  Test CE Loss:    {metrics['loss']:.6f}\n"
            f"  Confusion Matrix:{metrics['confusion_matrix'].shape}"
        )
        return

    specs = discover_project_checkpoints(
        seeds=args.seeds,
        include_ablation=not args.no_ablation,
    )
    metadata = load_cifar100_metadata(DATA_ROOT)
    print(f"Running CIFAR-100 test evaluation on {device} for {len(specs)} checkpoints...", flush=True)
    evaluate_checkpoints(
        specs,
        test_loader,
        device,
        results_dir=args.results_dir,
        cm_archive_path=args.cm_archive,
        metadata=metadata,
    )


if __name__ == "__main__":
    main()
