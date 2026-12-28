"""Multi-seed 30-epoch training runner for E1-E6 Student experiments (seeds 42, 123, 456)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path
import time
from typing import Any

from hpo import notify_macos
from train import build_parser as build_train_parser, resolve_run_config, run_experiment

ROOT = Path(__file__).resolve().parent
STUDENT_EXPERIMENTS: tuple[tuple[str, str, str], ...] = (
    ("E1", "baseline", "configs/baseline.yaml"),
    ("E2", "response", "configs/response.yaml"),
    ("E3", "feature", "configs/feature.yaml"),
    ("E4", "attention", "configs/attention.yaml"),
    ("E5", "hybrid_fixed", "configs/hybrid_fixed.yaml"),
    ("E6", "hybrid_dynamic", "configs/hybrid_dynamic.yaml"),
)
SUMMARY_FIELDS = (
    "experiment",
    "method",
    "seed",
    "run",
    "epochs",
    "best_epoch",
    "best_val_loss",
    "best_val_accuracy",
    "elapsed_seconds",
    "checkpoint",
    "history",
)


def resolve_existing_seed42_paths(
    method: str,
    *,
    checkpoint_dir: Path,
    experiment_dir: Path,
) -> tuple[Path, Path]:
    """Return checkpoint and history paths, accounting for Phase 8's E1 baseline naming."""
    if method == "baseline":
        legacy_ckpt = checkpoint_dir / "student_baseline_seed42.pth"
        legacy_hist = experiment_dir / "E1" / "history.csv"
        if legacy_ckpt.exists() and legacy_hist.exists():
            return legacy_ckpt, legacy_hist
    run_name = f"{method}_seed42"
    return checkpoint_dir / f"{run_name}.pth", experiment_dir / run_name / "history.csv"


def summarize_history(history_path: Path) -> tuple[int, int, float, float, float]:
    """Read (epochs_count, best_epoch, best_val_loss, best_val_acc, total_seconds) from history.csv."""
    with history_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Empty history file: {history_path}")
    best = max(rows, key=lambda r: float(r["val_accuracy"]))
    time_key = "seconds" if "seconds" in rows[0] else "epoch_time"
    total_sec = sum(float(r[time_key]) for r in rows)
    return (
        len(rows),
        int(best["epoch"]),
        float(best["val_loss"]),
        float(best["val_accuracy"]),
        total_sec,
    )


def aggregate_seed_stats(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compute sample mean and sample std of best validation metrics per Student method."""
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)

    stats: dict[str, dict[str, Any]] = {}
    for exp_id, method, _ in STUDENT_EXPERIMENTS:
        method_rows = sorted(by_method.get(method, []), key=lambda r: int(r["seed"]))
        if not method_rows:
            continue
        accs = [float(r["best_val_accuracy"]) for r in method_rows]
        losses = [float(r["best_val_loss"]) for r in method_rows]
        n = len(accs)
        mean_acc = sum(accs) / n
        std_acc = math.sqrt(sum((x - mean_acc) ** 2 for x in accs) / (n - 1)) if n > 1 else 0.0
        mean_loss = sum(losses) / n
        std_loss = math.sqrt(sum((x - mean_loss) ** 2 for x in losses) / (n - 1)) if n > 1 else 0.0
        stats[method] = {
            "experiment": exp_id,
            "seeds": [int(r["seed"]) for r in method_rows],
            "count": n,
            "val_accuracy_mean": mean_acc,
            "val_accuracy_std": std_acc,
            "val_loss_mean": mean_loss,
            "val_loss_std": std_loss,
            "per_seed_val_accuracy": {str(int(r["seed"])): float(r["best_val_accuracy"]) for r in method_rows},
        }
    return stats


def _load_summary(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _save_summary(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (int(r["seed"]), r["experiment"]))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[123, 456],
        help="Seeds to train across E1-E6 (default: 123 456)",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--teacher-checkpoint", default="checkpoints/teacher_best.pth")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--experiment-dir", default="experiments")
    parser.add_argument("--summary-dir", default="experiments/multiseed")
    parser.add_argument("--log-interval", type=int, default=500)
    parser.add_argument("--no-notify", action="store_true")
    return parser


def run_multiseed(
    args: argparse.Namespace,
    *,
    loaders: tuple[Any, Any] | None = None,
    device: Any | None = None,
) -> dict[str, Any]:
    """Train all E1-E6 Student models for each requested seed and update aggregated stats."""
    if args.epochs < 1:
        raise ValueError("epochs must be >= 1")

    ckpt_dir = Path(args.checkpoint_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = ROOT / ckpt_dir
    exp_dir = Path(args.experiment_dir)
    if not exp_dir.is_absolute():
        exp_dir = ROOT / exp_dir
    summary_dir = Path(args.summary_dir)
    if not summary_dir.is_absolute():
        summary_dir = ROOT / summary_dir

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    summary_path = summary_dir / "summary.csv"
    stats_path = summary_dir / "validation_stats.json"
    rows = _load_summary(summary_path)
    by_key: dict[tuple[str, int], dict[str, Any]] = {
        (r["method"], int(r["seed"])): r for r in rows
    }

    # Automatically ingest completed seed=42 runs if present in checkpoint/experiment dirs.
    for exp_id, method, _ in STUDENT_EXPERIMENTS:
        if (method, 42) in by_key:
            continue
        s42_ckpt, s42_hist = resolve_existing_seed42_paths(
            method, checkpoint_dir=ckpt_dir, experiment_dir=exp_dir
        )
        if s42_ckpt.exists() and s42_hist.exists():
            ep_count, best_ep, best_loss, best_acc, total_sec = summarize_history(s42_hist)
            if ep_count == args.epochs:
                by_key[(method, 42)] = {
                    "experiment": exp_id,
                    "method": method,
                    "seed": 42,
                    "run": s42_ckpt.stem,
                    "epochs": ep_count,
                    "best_epoch": best_ep,
                    "best_val_loss": f"{best_loss:.6f}",
                    "best_val_accuracy": f"{best_acc:.6f}",
                    "elapsed_seconds": f"{total_sec:.1f}",
                    "checkpoint": str(s42_ckpt),
                    "history": str(s42_hist),
                }

    train_parser = build_train_parser()
    total_planned = len(args.seeds) * len(STUDENT_EXPERIMENTS)
    run_index = 0
    started_all = time.perf_counter()
    completed_durations: list[float] = []

    for seed in args.seeds:
        print(f"\n================ Multi-Seed Training: seed={seed} ================", flush=True)
        for exp_id, method, cfg_rel in STUDENT_EXPERIMENTS:
            run_index += 1
            run_name = f"{method}_seed{seed}"
            expected_ckpt = ckpt_dir / f"{run_name}.pth"
            expected_hist = exp_dir / run_name / "history.csv"

            # Skip if already completed for this epoch budget.
            if (method, seed) in by_key and int(by_key[(method, seed)]["epochs"]) == args.epochs:
                existing = by_key[(method, seed)]
                print(
                    f"[{run_index}/{total_planned}] SKIP {exp_id} {run_name} "
                    f"(already recorded: val_acc={float(existing['best_val_accuracy']):.2%})",
                    flush=True,
                )
                continue
            if expected_ckpt.exists() and expected_hist.exists():
                ep_count, best_ep, best_loss, best_acc, total_sec = summarize_history(expected_hist)
                if ep_count == args.epochs:
                    print(
                        f"[{run_index}/{total_planned}] SKIP {exp_id} {run_name} "
                        f"(already on disk: val_acc={best_acc:.2%})",
                        flush=True,
                    )
                    by_key[(method, seed)] = {
                        "experiment": exp_id,
                        "method": method,
                        "seed": seed,
                        "run": run_name,
                        "epochs": ep_count,
                        "best_epoch": best_ep,
                        "best_val_loss": f"{best_loss:.6f}",
                        "best_val_accuracy": f"{best_acc:.6f}",
                        "elapsed_seconds": f"{total_sec:.1f}",
                        "checkpoint": str(expected_ckpt),
                        "history": str(expected_hist),
                    }
                    _save_summary(list(by_key.values()), summary_path)
                    continue

            eta_text = ""
            if completed_durations:
                remaining = total_planned - run_index + 1
                avg_sec = sum(completed_durations) / len(completed_durations)
                eta_text = f" | est remaining ~{avg_sec * remaining / 60:.1f} min"
            print(f"\n[{run_index}/{total_planned}] START {exp_id} {run_name} ({cfg_rel}){eta_text}", flush=True)

            state_path = exp_dir / run_name / "last_state.pt"
            cli = [
                "--config", str(ROOT / cfg_rel),
                "--run", run_name,
                "--seed", str(seed),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--teacher-checkpoint", args.teacher_checkpoint,
                "--checkpoint-dir", str(ckpt_dir),
                "--experiment-dir", str(exp_dir),
                "--log-interval", str(args.log_interval),
            ]
            if args.max_train_samples is not None:
                cli.extend(["--max-train-samples", str(args.max_train_samples)])
            if args.max_val_samples is not None:
                cli.extend(["--max-val-samples", str(args.max_val_samples)])
            if state_path.exists():
                cli.append("--resume")

            run_cfg = resolve_run_config(train_parser.parse_args(cli))
            t0 = time.perf_counter()
            result = run_experiment(run_cfg, loaders=loaders, device=device, verify_best_checkpoint=True)
            elapsed = time.perf_counter() - t0
            completed_durations.append(elapsed)

            by_key[(method, seed)] = {
                "experiment": exp_id,
                "method": method,
                "seed": seed,
                "run": run_name,
                "epochs": args.epochs,
                "best_epoch": result["best_epoch"],
                "best_val_loss": f"{result['best_val_loss']:.6f}",
                "best_val_accuracy": f"{result['best_val_accuracy']:.6f}",
                "elapsed_seconds": f"{elapsed:.1f}",
                "checkpoint": result["checkpoint"],
                "history": result["history"],
            }
            _save_summary(list(by_key.values()), summary_path)
            stats = aggregate_seed_stats(list(by_key.values()))
            stats_path.write_text(json.dumps(stats, indent=2) + "\n")

    final_rows = list(by_key.values())
    _save_summary(final_rows, summary_path)
    stats = aggregate_seed_stats(final_rows)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")

    total_minutes = (time.perf_counter() - started_all) / 60.0
    print("\n============================================================", flush=True)
    print(f"MULTI-SEED TRAINING COMPLETED (seeds={args.seeds}) in {total_minutes:.1f} min", flush=True)
    print(f"Summary CSV: {summary_path}", flush=True)
    print(f"Stats JSON:  {stats_path}", flush=True)
    print("============================================================", flush=True)

    if not args.no_notify:
        notify_macos(
            "Knowledge Distillation — Multi-Seed Egitimi Bitti",
            f"Seeds {args.seeds} ({total_minutes:.1f} dk) tamamlandi. Sonuclar: experiments/multiseed/summary.csv",
        )

    return {
        "summary_path": str(summary_path),
        "stats_path": str(stats_path),
        "stats": stats,
        "rows_recorded": len(final_rows),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    run_multiseed(parser.parse_args(argv))


if __name__ == "__main__":
    main()
