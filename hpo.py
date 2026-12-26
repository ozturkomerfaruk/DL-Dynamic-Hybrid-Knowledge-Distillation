"""Sequential 5-step hyperparameter optimization runner for Phase 17 (validation-only)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from train import RunConfig, run_experiment

ROOT = Path(__file__).resolve().parent
SUMMARY_FIELDS = (
    "step",
    "trial",
    "method",
    "lr",
    "temperature",
    "lambda_kd",
    "fixed_weights",
    "response_min",
    "response_max",
    "epochs",
    "best_epoch",
    "best_val_loss",
    "best_val_accuracy",
    "elapsed_seconds",
    "checkpoint",
)


@dataclass(frozen=True)
class TrialSpec:
    """Single hyperparameter search trial specification."""

    step: int
    name: str
    method: str
    lr: float
    temperature: float = 4.0
    lambda_kd: float = 1.0
    fixed_weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    response_min: float = 0.2
    response_max: float = 0.8


def build_step_trials(step: int, selected: dict[str, Any]) -> list[TrialSpec]:
    """Return the controlled search trials for one of the five Phase 17 steps."""
    lr = float(selected.get("lr", 0.001))
    temperature = float(selected.get("response_temperature", 4.0))
    hybrid_lambda = float(selected.get("hybrid_fixed_lambda_kd", 1.0))

    if step == 1:
        return [
            TrialSpec(step=1, name="step1_baseline_lr1e-3", method="baseline", lr=0.001),
            TrialSpec(step=1, name="step1_baseline_lr3e-4", method="baseline", lr=0.0003),
        ]
    if step == 2:
        # Guide Section 17 Random Search trials for Response KD.
        return [
            TrialSpec(step=2, name="step2_response_T2_l0.5", method="response", lr=lr, temperature=2.0, lambda_kd=0.5),
            TrialSpec(step=2, name="step2_response_T4_l1.0", method="response", lr=lr, temperature=4.0, lambda_kd=1.0),
            TrialSpec(step=2, name="step2_response_T6_l0.25", method="response", lr=lr, temperature=6.0, lambda_kd=0.25),
            TrialSpec(step=2, name="step2_response_T8_l2.0", method="response", lr=lr, temperature=8.0, lambda_kd=2.0),
        ]
    if step == 3:
        return [
            TrialSpec(step=3, name="step3_feature_l0.5", method="feature", lr=lr, lambda_kd=0.5),
            TrialSpec(step=3, name="step3_feature_l1.0", method="feature", lr=lr, lambda_kd=1.0),
            TrialSpec(step=3, name="step3_feature_l2.0", method="feature", lr=lr, lambda_kd=2.0),
            TrialSpec(step=3, name="step3_attention_l0.5", method="attention", lr=lr, lambda_kd=0.5),
            TrialSpec(step=3, name="step3_attention_l1.0", method="attention", lr=lr, lambda_kd=1.0),
            TrialSpec(step=3, name="step3_attention_l2.0", method="attention", lr=lr, lambda_kd=2.0),
        ]
    if step == 4:
        return [
            TrialSpec(step=4, name="step4_hybrid_fixed_l0.25", method="hybrid_fixed", lr=lr, temperature=temperature, lambda_kd=0.25),
            TrialSpec(step=4, name="step4_hybrid_fixed_l0.5", method="hybrid_fixed", lr=lr, temperature=temperature, lambda_kd=0.5),
            TrialSpec(step=4, name="step4_hybrid_fixed_l1.0", method="hybrid_fixed", lr=lr, temperature=temperature, lambda_kd=1.0),
        ]
    if step == 5:
        return [
            TrialSpec(
                step=5,
                name="step5_hybrid_dynamic_r0.2_0.8",
                method="hybrid_dynamic",
                lr=lr,
                temperature=temperature,
                lambda_kd=hybrid_lambda,
                response_min=0.2,
                response_max=0.8,
            ),
            TrialSpec(
                step=5,
                name="step5_hybrid_dynamic_r0.1_0.7",
                method="hybrid_dynamic",
                lr=lr,
                temperature=temperature,
                lambda_kd=hybrid_lambda,
                response_min=0.1,
                response_max=0.7,
            ),
            TrialSpec(
                step=5,
                name="step5_hybrid_dynamic_r0.3_0.9",
                method="hybrid_dynamic",
                lr=lr,
                temperature=temperature,
                lambda_kd=hybrid_lambda,
                response_min=0.3,
                response_max=0.9,
            ),
        ]
    raise ValueError(f"Unsupported HPO step: {step}. Expected 1..5.")


def select_best_trial(rows: Sequence[dict[str, Any]], *, method: str) -> dict[str, Any]:
    """Select the trial with highest validation accuracy (tie-broken by lower val loss)."""
    candidates = [r for r in rows if r["method"] == method]
    if not candidates:
        raise ValueError(f"No HPO trial results found for method '{method}'")
    return max(
        candidates,
        key=lambda r: (float(r["best_val_accuracy"]), -float(r["best_val_loss"])),
    )


def update_selected_hyperparams(selected: dict[str, Any], step: int, step_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Update the best discovered hyperparameters after completing one HPO step."""
    updated = dict(selected)
    if step == 1:
        best = select_best_trial(step_rows, method="baseline")
        updated["lr"] = float(best["lr"])
        updated["baseline_best_trial"] = best["trial"]
    elif step == 2:
        best = select_best_trial(step_rows, method="response")
        updated["response_temperature"] = float(best["temperature"])
        updated["response_lambda_kd"] = float(best["lambda_kd"])
        updated["response_best_trial"] = best["trial"]
    elif step == 3:
        best_f = select_best_trial(step_rows, method="feature")
        best_a = select_best_trial(step_rows, method="attention")
        updated["feature_lambda_kd"] = float(best_f["lambda_kd"])
        updated["feature_best_trial"] = best_f["trial"]
        updated["attention_lambda_kd"] = float(best_a["lambda_kd"])
        updated["attention_best_trial"] = best_a["trial"]
    elif step == 4:
        best = select_best_trial(step_rows, method="hybrid_fixed")
        updated["hybrid_fixed_lambda_kd"] = float(best["lambda_kd"])
        updated["hybrid_fixed_best_trial"] = best["trial"]
    elif step == 5:
        best = select_best_trial(step_rows, method="hybrid_dynamic")
        updated["dynamic_response_min"] = float(best["response_min"])
        updated["dynamic_response_max"] = float(best["response_max"])
        updated["hybrid_dynamic_best_trial"] = best["trial"]
    return updated


def notify_macos(title: str, message: str) -> None:
    """Emit a terminal bell and a native macOS desktop notification when available."""
    sys.stdout.write("\a")
    sys.stdout.flush()
    if sys.platform != "darwin" or shutil.which("osascript") is None:
        return
    safe_title = title.replace('"', '\\"')
    safe_message = message.replace('"', '\\"')
    script = f'display notification "{safe_message}" with title "{safe_title}" sound name "Glass"'
    subprocess.run(["osascript", "-e", script], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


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


def _format_weights(weights: tuple[float, float, float]) -> str:
    return ",".join(f"{w:.4f}" for w in weights)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=[1, 2, 3, 4, 5],
        help="HPO steps to execute sequentially (default: 1 2 3 4 5)",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Short training epochs per HPO trial")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-checkpoint", default="checkpoints/teacher_best.pth")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default="checkpoints/hpo")
    parser.add_argument("--experiment-dir", default="experiments/hpo")
    parser.add_argument("--log-interval", type=int, default=500)
    parser.add_argument("--no-notify", action="store_true", help="Disable macOS completion notification")
    return parser


def run_hpo(
    args: argparse.Namespace,
    *,
    loaders: tuple[Any, Any] | None = None,
    device: Any | None = None,
) -> dict[str, Any]:
    """Run selected HPO steps sequentially, skipping completed trials and saving live summaries."""
    if args.epochs < 1:
        raise ValueError("epochs must be >= 1")

    exp_dir = Path(args.experiment_dir)
    if not exp_dir.is_absolute():
        exp_dir = ROOT / exp_dir
    ckpt_dir = Path(args.checkpoint_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = ROOT / ckpt_dir
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    summary_path = exp_dir / "summary.csv"
    best_path = exp_dir / "best_hyperparams.json"
    rows = _load_summary(summary_path)
    completed_by_name = {r["trial"]: r for r in rows}
    selected: dict[str, Any] = json.loads(best_path.read_text()) if best_path.exists() else {}

    started_all = time.perf_counter()
    completed_durations: list[float] = []
    ordered_steps = sorted(set(args.steps))
    total_planned = sum(len(build_step_trials(s, selected)) for s in ordered_steps)
    trial_index = 0

    for step in ordered_steps:
        trials = build_step_trials(step, selected)
        print(f"\n================ HPO Step {step} ({len(trials)} trials) ================", flush=True)
        step_rows: list[dict[str, Any]] = []

        for spec in trials:
            trial_index += 1
            if spec.name in completed_by_name and int(completed_by_name[spec.name]["epochs"]) == args.epochs:
                existing = completed_by_name[spec.name]
                print(
                    f"[{trial_index}/{total_planned}] SKIP {spec.name} "
                    f"(already done: val_acc={float(existing['best_val_accuracy']):.2%})",
                    flush=True,
                )
                step_rows.append(existing)
                continue

            eta_text = ""
            if completed_durations:
                remaining = total_planned - trial_index + 1
                avg_sec = sum(completed_durations) / len(completed_durations)
                eta_text = f" | est remaining ~{avg_sec * remaining / 60:.1f} min"
            print(
                f"\n[{trial_index}/{total_planned}] START {spec.name} "
                f"(method={spec.method}, lr={spec.lr}, T={spec.temperature}, "
                f"lambda={spec.lambda_kd}, r=[{spec.response_min},{spec.response_max}]){eta_text}",
                flush=True,
            )

            trial_started = time.perf_counter()
            state_path = exp_dir / spec.name / "last_state.pt"
            run_cfg = RunConfig(
                method=spec.method,
                run=spec.name,
                seed=args.seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=spec.lr,
                temperature=spec.temperature,
                lambda_kd=spec.lambda_kd,
                fixed_weights=spec.fixed_weights,
                response_min=spec.response_min,
                response_max=spec.response_max,
                teacher_checkpoint=args.teacher_checkpoint,
                max_train_samples=args.max_train_samples,
                max_val_samples=args.max_val_samples,
                checkpoint_dir=str(ckpt_dir),
                experiment_dir=str(exp_dir),
                log_interval=args.log_interval if args.log_interval and args.log_interval > 0 else None,
                resume=state_path.exists(),
                overwrite=False,
            )
            result = run_experiment(run_cfg, loaders=loaders, device=device, verify_best_checkpoint=True)
            elapsed = time.perf_counter() - trial_started
            completed_durations.append(elapsed)

            row = {
                "step": step,
                "trial": spec.name,
                "method": spec.method,
                "lr": spec.lr,
                "temperature": spec.temperature,
                "lambda_kd": spec.lambda_kd,
                "fixed_weights": _format_weights(spec.fixed_weights),
                "response_min": spec.response_min,
                "response_max": spec.response_max,
                "epochs": args.epochs,
                "best_epoch": result["best_epoch"],
                "best_val_loss": f"{result['best_val_loss']:.6f}",
                "best_val_accuracy": f"{result['best_val_accuracy']:.6f}",
                "elapsed_seconds": f"{elapsed:.1f}",
                "checkpoint": result["checkpoint"],
            }
            rows = [r for r in rows if r["trial"] != spec.name]
            rows.append(row)
            completed_by_name[spec.name] = row
            step_rows.append(row)
            _save_summary(rows, summary_path)

        selected = update_selected_hyperparams(selected, step, step_rows)
        best_path.write_text(json.dumps(selected, indent=2) + "\n")
        print(f"--- Step {step} complete. Selected so far: {json.dumps(selected)}", flush=True)

    total_minutes = (time.perf_counter() - started_all) / 60.0
    print("\n============================================================", flush=True)
    print(f"ALL HPO STEPS COMPLETED in {total_minutes:.1f} min", flush=True)
    print(f"Summary CSV: {summary_path}", flush=True)
    print(f"Best params: {best_path}", flush=True)
    print(json.dumps(selected, indent=2), flush=True)
    print("============================================================", flush=True)

    if not args.no_notify:
        notify_macos(
            "Knowledge Distillation — Faz 17 HPO Tamamlandi",
            f"Tum HPO adimlari {total_minutes:.1f} dk icinde bitti. Sonuclar: experiments/hpo/summary.csv",
        )

    return {
        "summary_path": str(summary_path),
        "best_path": str(best_path),
        "selected": selected,
        "trials_recorded": len(rows),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    run_hpo(parser.parse_args(argv))


if __name__ == "__main__":
    main()
