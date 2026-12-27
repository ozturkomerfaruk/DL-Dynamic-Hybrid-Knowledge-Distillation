"""Comprehensive Phase 18 ablation study runner (pairwise, stage, and mean-weight control)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader
import yaml

from hpo import notify_macos
from src.dataset import DATA_ROOT, make_loaders
from src.losses.hybrid_loss import dynamic_weights, teacher_confidence
from src.train_teacher import load_frozen_teacher
from src.utils import get_device, set_seed
from train import RunConfig, run_experiment

ROOT = Path(__file__).resolve().parent
SUMMARY_FIELDS = (
    "group",
    "run",
    "method",
    "stages",
    "lr",
    "temperature",
    "lambda_kd",
    "fixed_weights",
    "epochs",
    "best_epoch",
    "best_val_loss",
    "best_val_accuracy",
    "elapsed_seconds",
    "checkpoint",
)


@dataclass(frozen=True)
class AblationSpec:
    """Configuration for a single Phase 18 ablation experiment."""

    group: str
    run: str
    method: str
    stages: tuple[str, ...] = ("stage2", "stage3")
    lr: float = 0.001
    temperature: float = 4.0
    lambda_kd: float = 1.0
    fixed_weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


@torch.no_grad()
def compute_mean_dynamic_weights(
    teacher: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    response_min: float,
    response_max: float,
) -> dict[str, Any]:
    """Compute exact sample-averaged dynamic weights of the frozen teacher over a loader."""
    teacher.eval()
    total_samples = 0
    conf_sum = 0.0
    conf_sq_sum = 0.0
    conf_min = math.inf
    conf_max = -math.inf
    wr_sum = 0.0
    wf_sum = 0.0
    wa_sum = 0.0

    for images, _ in loader:
        images = images.to(device)
        logits, _ = teacher(images)
        conf = teacher_confidence(logits).cpu().double()
        wr, wf, wa = dynamic_weights(logits, response_min=response_min, response_max=response_max)
        wr, wf, wa = wr.cpu().double(), wf.cpu().double(), wa.cpu().double()

        batch_n = conf.numel()
        total_samples += batch_n
        conf_sum += conf.sum().item()
        conf_sq_sum += conf.pow(2).sum().item()
        conf_min = min(conf_min, conf.min().item())
        conf_max = max(conf_max, conf.max().item())
        wr_sum += wr.sum().item()
        wf_sum += wf.sum().item()
        wa_sum += wa.sum().item()

    if total_samples == 0:
        raise ValueError("loader must contain at least one example")

    mean_conf = conf_sum / total_samples
    var_conf = max(0.0, conf_sq_sum / total_samples - mean_conf**2)
    mean_wr = wr_sum / total_samples
    mean_wf = wf_sum / total_samples
    mean_wa = wa_sum / total_samples
    weight_sum = mean_wr + mean_wf + mean_wa
    mean_wr, mean_wf, mean_wa = mean_wr / weight_sum, mean_wf / weight_sum, mean_wa / weight_sum

    return {
        "samples": total_samples,
        "response_min": response_min,
        "response_max": response_max,
        "confidence_mean": mean_conf,
        "confidence_std": math.sqrt(var_conf),
        "confidence_min": conf_min,
        "confidence_max": conf_max,
        "mean_weights": [mean_wr, mean_wf, mean_wa],
    }


def load_phase17_defaults() -> dict[str, Any]:
    """Read HPO-selected hyperparameters from configs/*.yaml for consistent ablations."""
    feature_cfg = yaml.safe_load((ROOT / "configs/feature.yaml").read_text())
    hybrid_fixed_cfg = yaml.safe_load((ROOT / "configs/hybrid_fixed.yaml").read_text())
    hybrid_dyn_cfg = yaml.safe_load((ROOT / "configs/hybrid_dynamic.yaml").read_text())
    return {
        "lr": float(hybrid_dyn_cfg["training"]["lr"]),
        "temperature": float(hybrid_dyn_cfg["distillation"]["temperature"]),
        "hybrid_lambda_kd": float(hybrid_fixed_cfg["distillation"]["lambda_kd"]),
        "feature_lambda_kd": float(feature_cfg["distillation"]["lambda_kd"]),
        "response_min": float(hybrid_dyn_cfg["distillation"]["dynamic_weights"]["response_min"]),
        "response_max": float(hybrid_dyn_cfg["distillation"]["dynamic_weights"]["response_max"]),
    }


def build_ablation_specs(
    mean_weights: tuple[float, float, float],
    defaults: dict[str, Any] | None = None,
) -> list[AblationSpec]:
    """Return all six Phase 18 ablation specs (pairwise, stage, and mean-weight control)."""
    cfg = load_phase17_defaults() if defaults is None else defaults
    lr = float(cfg["lr"])
    temperature = float(cfg["temperature"])
    hybrid_lambda = float(cfg["hybrid_lambda_kd"])
    feature_lambda = float(cfg["feature_lambda_kd"])

    return [
        # Pairwise KD component combinations
        AblationSpec(
            group="pairwise",
            run="ablation_response_feature_seed42",
            method="hybrid_fixed",
            lr=lr,
            temperature=temperature,
            lambda_kd=hybrid_lambda,
            fixed_weights=(0.5, 0.5, 0.0),
        ),
        AblationSpec(
            group="pairwise",
            run="ablation_response_attention_seed42",
            method="hybrid_fixed",
            lr=lr,
            temperature=temperature,
            lambda_kd=hybrid_lambda,
            fixed_weights=(0.5, 0.0, 0.5),
        ),
        AblationSpec(
            group="pairwise",
            run="ablation_feature_attention_seed42",
            method="hybrid_fixed",
            lr=lr,
            temperature=temperature,
            lambda_kd=hybrid_lambda,
            fixed_weights=(0.0, 0.5, 0.5),
        ),
        # Intermediate stage ablations (compared directly against E3 stage2+stage3 at lambda=2.0)
        AblationSpec(
            group="stage",
            run="ablation_feature_stage2_seed42",
            method="feature",
            stages=("stage2",),
            lr=lr,
            temperature=temperature,
            lambda_kd=feature_lambda,
        ),
        AblationSpec(
            group="stage",
            run="ablation_feature_stage3_seed42",
            method="feature",
            stages=("stage3",),
            lr=lr,
            temperature=temperature,
            lambda_kd=feature_lambda,
        ),
        # Strong control: fixed weights equal to Dynamic Hybrid's empirical training mean weights
        AblationSpec(
            group="mean_weight_control",
            run="ablation_dynamic_mean_fixed_seed42",
            method="hybrid_fixed",
            lr=lr,
            temperature=temperature,
            lambda_kd=hybrid_lambda,
            fixed_weights=mean_weights,
        ),
    ]


def _load_summary(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _save_summary(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-checkpoint", default="checkpoints/teacher_best.pth")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default="checkpoints/ablation")
    parser.add_argument("--experiment-dir", default="experiments/ablation")
    parser.add_argument("--log-interval", type=int, default=500)
    parser.add_argument("--no-notify", action="store_true")
    return parser


def run_ablation(
    args: argparse.Namespace,
    *,
    loaders: tuple[DataLoader, DataLoader] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compute teacher mean dynamic weights and execute all six Phase 18 ablation runs."""
    if args.epochs < 1:
        raise ValueError("epochs must be >= 1")

    device = get_device() if device is None else device
    exp_dir = Path(args.experiment_dir)
    if not exp_dir.is_absolute():
        exp_dir = ROOT / exp_dir
    ckpt_dir = Path(args.checkpoint_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = ROOT / ckpt_dir
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    defaults = load_phase17_defaults()
    teacher_ckpt = Path(args.teacher_checkpoint)
    if not teacher_ckpt.is_absolute():
        teacher_ckpt = ROOT / teacher_ckpt

    mean_weights_path = exp_dir / "teacher_mean_weights.json"
    if mean_weights_path.exists():
        weight_stats = json.loads(mean_weights_path.read_text())
    else:
        print("Computing frozen E0 Teacher empirical mean dynamic weights over training split...", flush=True)
        set_seed(args.seed)
        if loaders is None:
            train_loader, _, _ = make_loaders(
                batch_size=args.batch_size,
                seed=args.seed,
                root=DATA_ROOT,
                download=not (DATA_ROOT / "cifar-100-python").exists(),
            )
            if args.max_train_samples is not None and args.max_train_samples < len(train_loader.dataset):
                from torch.utils.data import Subset

                train_loader = DataLoader(
                    Subset(train_loader.dataset, list(range(args.max_train_samples))),
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=0,
                )
        else:
            train_loader = loaders[0]

        teacher = load_frozen_teacher(teacher_ckpt, device)
        weight_stats = compute_mean_dynamic_weights(
            teacher,
            train_loader,
            device,
            response_min=defaults["response_min"],
            response_max=defaults["response_max"],
        )
        del teacher
        mean_weights_path.write_text(json.dumps(weight_stats, indent=2) + "\n")
        print(f"Empirical teacher dynamic weight stats: {json.dumps(weight_stats)}", flush=True)

    mean_weights = tuple(float(w) for w in weight_stats["mean_weights"])
    specs = build_ablation_specs(mean_weights, defaults=defaults)  # type: ignore[arg-type]

    summary_path = exp_dir / "summary.csv"
    rows = _load_summary(summary_path)
    completed_by_name = {r["run"]: r for r in rows}

    started_all = time.perf_counter()
    completed_durations: list[float] = []

    for index, spec in enumerate(specs, start=1):
        if spec.run in completed_by_name and int(completed_by_name[spec.run]["epochs"]) == args.epochs:
            existing = completed_by_name[spec.run]
            print(
                f"[{index}/{len(specs)}] SKIP {spec.run} "
                f"(already done: val_acc={float(existing['best_val_accuracy']):.2%})",
                flush=True,
            )
            continue

        eta_text = ""
        if completed_durations:
            remaining = len(specs) - index + 1
            avg_sec = sum(completed_durations) / len(completed_durations)
            eta_text = f" | est remaining ~{avg_sec * remaining / 60:.1f} min"

        weights_str = ",".join(f"{w:.6f}" for w in spec.fixed_weights)
        print(
            f"\n[{index}/{len(specs)}] START {spec.run} (group={spec.group}, method={spec.method}, "
            f"stages={list(spec.stages)}, lambda={spec.lambda_kd}, weights=[{weights_str}]){eta_text}",
            flush=True,
        )

        run_started = time.perf_counter()
        state_path = exp_dir / spec.run / "last_state.pt"
        run_cfg = RunConfig(
            method=spec.method,
            run=spec.run,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=spec.lr,
            temperature=spec.temperature,
            lambda_kd=spec.lambda_kd,
            stages=spec.stages,
            fixed_weights=spec.fixed_weights,
            teacher_checkpoint=str(teacher_ckpt),
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            checkpoint_dir=str(ckpt_dir),
            experiment_dir=str(exp_dir),
            log_interval=args.log_interval if args.log_interval and args.log_interval > 0 else None,
            resume=state_path.exists(),
            overwrite=False,
        )
        result = run_experiment(run_cfg, loaders=loaders, device=device, verify_best_checkpoint=True)
        elapsed = time.perf_counter() - run_started
        completed_durations.append(elapsed)

        row = {
            "group": spec.group,
            "run": spec.run,
            "method": spec.method,
            "stages": "+".join(spec.stages),
            "lr": spec.lr,
            "temperature": spec.temperature,
            "lambda_kd": spec.lambda_kd,
            "fixed_weights": weights_str,
            "epochs": args.epochs,
            "best_epoch": result["best_epoch"],
            "best_val_loss": f"{result['best_val_loss']:.6f}",
            "best_val_accuracy": f"{result['best_val_accuracy']:.6f}",
            "elapsed_seconds": f"{elapsed:.1f}",
            "checkpoint": result["checkpoint"],
        }
        rows = [r for r in rows if r["run"] != spec.run]
        rows.append(row)
        completed_by_name[spec.run] = row
        _save_summary(rows, summary_path)

    total_minutes = (time.perf_counter() - started_all) / 60.0
    print("\n============================================================", flush=True)
    print(f"ALL PHASE 18 ABLATIONS COMPLETED in {total_minutes:.1f} min", flush=True)
    print(f"Mean dynamic weights: {mean_weights_path}", flush=True)
    print(f"Summary CSV: {summary_path}", flush=True)
    print("============================================================", flush=True)

    if not args.no_notify:
        notify_macos(
            "Knowledge Distillation — Faz 18 Ablation Tamamlandi",
            f"Tum 6 ablation deneyi {total_minutes:.1f} dk icinde bitti. Sonuclar: experiments/ablation/summary.csv",
        )

    return {
        "summary_path": str(summary_path),
        "mean_weights_path": str(mean_weights_path),
        "weight_stats": weight_stats,
        "runs_recorded": len(rows),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    run_ablation(parser.parse_args(argv))


if __name__ == "__main__":
    main()
