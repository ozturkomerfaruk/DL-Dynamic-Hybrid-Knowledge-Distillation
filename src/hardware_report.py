"""Measure Apple MPS training memory footprint and summarize Phase 23 hardware timings."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import platform
import subprocess
from typing import Any

import torch

from src.losses import TrainingMethod, compute_loss
from src.models.adapters import FeatureAdapters
from src.models.student import StudentModel
from src.models.teacher import TeacherModel
from src.train_teacher import load_frozen_teacher
from src.utils import get_device, set_seed

ROOT = Path(__file__).resolve().parents[1]


def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except Exception:
        return "unknown"


def _clear_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def measure_training_step_memory(
    device: torch.device,
    *,
    teacher_checkpoint: Path = ROOT / "checkpoints/teacher_best.pth",
) -> list[dict[str, Any]]:
    """Run one real forward+backward+AdamW step per method and record MPS allocated memory."""
    configs: tuple[tuple[str, int], ...] = (
        ("teacher", 32),
        ("baseline", 32),
        ("response", 32),
        ("feature", 32),
        ("attention", 32),
        ("hybrid_fixed", 32),
        ("hybrid_dynamic", 32),
        ("hybrid_dynamic", 16),
    )
    rows: list[dict[str, Any]] = []
    for method_name, batch_size in configs:
        _clear_mps()
        set_seed(42)
        method = TrainingMethod(method_name)
        images = torch.randn(batch_size, 3, 64, 64, device=device)
        labels = torch.randint(0, 100, (batch_size,), device=device)

        model = TeacherModel(pretrained=False).to(device) if method is TrainingMethod.TEACHER else StudentModel().to(device)
        teacher = load_frozen_teacher(teacher_checkpoint, device) if method.uses_teacher else None
        adapters = FeatureAdapters().to(device) if method.uses_adapters else None

        params = list(model.parameters()) + (list(adapters.parameters()) if adapters is not None else [])
        optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

        model.train()
        if adapters is not None:
            adapters.train()

        # Run 2 steps so AdamW momentum/variance buffers are materialized on device.
        peak_alloc_mb = 0.0
        peak_driver_mb = 0.0
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            s_logits, s_feats = model(images)
            t_logits, t_feats = (None, None)
            if teacher is not None:
                with torch.no_grad():
                    t_logits, t_feats = teacher(images)
            loss = compute_loss(
                method,
                s_logits,
                labels,
                student_features=s_feats,
                teacher_logits=t_logits,
                teacher_features=t_feats,
                adapters=adapters,
                temperature=4.0,
                lambda_kd=2.0 if method is TrainingMethod.FEATURE else 1.0,
                response_min=0.1,
                response_max=0.7,
            )
            loss.backward()
            if device.type == "mps":
                torch.mps.synchronize()
                peak_alloc_mb = max(peak_alloc_mb, torch.mps.current_allocated_memory() / (1024**2))
                peak_driver_mb = max(peak_driver_mb, torch.mps.driver_allocated_memory() / (1024**2))
            optimizer.step()
            if device.type == "mps":
                torch.mps.synchronize()
                peak_alloc_mb = max(peak_alloc_mb, torch.mps.current_allocated_memory() / (1024**2))
                peak_driver_mb = max(peak_driver_mb, torch.mps.driver_allocated_memory() / (1024**2))

        rows.append(
            {
                "method": method_name,
                "batch_size": batch_size,
                "mps_allocated_mb": round(peak_alloc_mb, 2),
                "mps_driver_mb": round(peak_driver_mb, 2),
            }
        )
        del optimizer, adapters, teacher, model, images, labels
        _clear_mps()
    return rows


def _sum_history(path: Path) -> tuple[int, float]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    time_key = "seconds" if "seconds" in rows[0] else "epoch_time"
    return len(rows), sum(float(r[time_key]) for r in rows)


def compile_training_durations(experiment_dir: Path = ROOT / "experiments") -> list[dict[str, Any]]:
    """Aggregate exact measured epoch counts and wall-clock minutes from all saved history.csv files."""
    groups: list[tuple[str, list[Path]]] = [
        ("Faz 7 · E0 Teacher (ResNet34, seed=42)", [experiment_dir / "E0" / "history.csv"]),
        ("Faz 8 · E1 Baseline (MobileNetV2, seed=42)", [experiment_dir / "E1" / "history.csv"]),
        (
            "Faz 17 · HPO (18 deneme × 10 epoch)",
            sorted((experiment_dir / "hpo").glob("step*/history.csv")),
        ),
        (
            "Faz 17 · E2–E6 Tam Eğitim (seed=42, 5 × 30 epoch)",
            [experiment_dir / f"{m}_seed42" / "history.csv" for m in ("response", "feature", "attention", "hybrid_fixed", "hybrid_dynamic")],
        ),
        (
            "Faz 18 · Ablation Study (6 × 30 epoch, seed=42)",
            sorted((experiment_dir / "ablation").glob("ablation_*/history.csv")),
        ),
        (
            "Çoklu Seed · E1–E6 (seed=123, 6 × 30 epoch)",
            [experiment_dir / f"{m}_seed123" / "history.csv" for m in ("baseline", "response", "feature", "attention", "hybrid_fixed", "hybrid_dynamic")],
        ),
        (
            "Çoklu Seed · E1–E6 (seed=456, 6 × 30 epoch)",
            [experiment_dir / f"{m}_seed456" / "history.csv" for m in ("baseline", "response", "feature", "attention", "hybrid_fixed", "hybrid_dynamic")],
        ),
    ]

    summary: list[dict[str, Any]] = []
    for label, paths in groups:
        valid = [p for p in paths if p.exists()]
        total_epochs = 0
        total_sec = 0.0
        for p in valid:
            ep, sec = _sum_history(p)
            total_epochs += ep
            total_sec += sec
        total_min = total_sec / 60.0
        sec_per_ep = total_sec / total_epochs if total_epochs > 0 else 0.0
        summary.append(
            {
                "stage": label,
                "runs": len(valid),
                "total_epochs": total_epochs,
                "total_minutes": round(total_min, 2),
                "total_hours": round(total_min / 60.0, 2),
                "avg_seconds_per_epoch": round(sec_per_ep, 2),
            }
        )
    return summary


def generate_hardware_report(
    *,
    results_dir: Path = ROOT / "results",
    experiment_dir: Path = ROOT / "experiments",
) -> dict[str, Any]:
    """Measure MPS memory per method, sum actual training runtimes, and save Phase 23 reports."""
    device = get_device()
    mem_bytes_str = _sysctl("hw.memsize")
    ram_gb = round(int(mem_bytes_str) / (1024**3), 1) if mem_bytes_str.isdigit() else None

    system_info = {
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
    }
    memory_rows = measure_training_step_memory(device)
    duration_rows = compile_training_durations(experiment_dir)

    totals = {
        "total_runs": sum(r["runs"] for r in duration_rows),
        "total_epochs": sum(r["total_epochs"] for r in duration_rows),
        "total_minutes": round(sum(r["total_minutes"] for r in duration_rows), 2),
        "total_hours": round(sum(r["total_minutes"] for r in duration_rows) / 60.0, 2),
    }

    # Specifically compute 540-epoch Student budget (E1-E6 x 3 seeds x 30 epochs) vs guide's 27h estimate.
    student_540_stages = {
        "Faz 8 · E1 Baseline (MobileNetV2, seed=42)",
        "Faz 17 · E2–E6 Tam Eğitim (seed=42, 5 × 30 epoch)",
        "Çoklu Seed · E1–E6 (seed=123, 6 × 30 epoch)",
        "Çoklu Seed · E1–E6 (seed=456, 6 × 30 epoch)",
    }
    student_540_min = sum(r["total_minutes"] for r in duration_rows if r["stage"] in student_540_stages)
    student_540_epochs = sum(r["total_epochs"] for r in duration_rows if r["stage"] in student_540_stages)
    totals["student_540_epochs"] = student_540_epochs
    totals["student_540_hours"] = round(student_540_min / 60.0, 2)
    totals["student_540_avg_min_per_epoch"] = round(student_540_min / max(1, student_540_epochs), 2)

    payload = {
        "system": system_info,
        "training_step_mps_memory": memory_rows,
        "training_durations": duration_rows,
        "totals": totals,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "hardware_summary.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")

    csv_path = results_dir / "hardware_summary.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=("stage", "runs", "total_epochs", "total_minutes", "total_hours", "avg_seconds_per_epoch"),
        )
        writer.writeheader()
        writer.writerows(duration_rows)

    print(f"Hardware: {system_info['cpu_brand']} | RAM={ram_gb} GB | PyTorch={torch.__version__} ({device})", flush=True)
    print("\nMPS Training Step Memory (AdamW buffers materialized):", flush=True)
    for r in memory_rows:
        print(f"  {r['method']:15s} (bs={r['batch_size']:2d}) | allocated={r['mps_allocated_mb']:6.2f} MB | driver={r['mps_driver_mb']:7.2f} MB", flush=True)
    print("\nMeasured Training Durations:", flush=True)
    for r in duration_rows:
        print(f"  {r['stage']:52s} | runs={r['runs']:2d} | epochs={r['total_epochs']:3d} | {r['total_minutes']:6.1f} min ({r['avg_seconds_per_epoch']:5.1f} s/ep)", flush=True)
    print(
        f"\nTOTAL: {totals['total_runs']} runs | {totals['total_epochs']} epochs | "
        f"{totals['total_minutes']:.1f} min ({totals['total_hours']:.2f} hours)\n"
        f"540-epoch E1-E6 3-seed Student total: {totals['student_540_hours']:.2f} hours "
        f"({totals['student_540_avg_min_per_epoch']:.2f} min/epoch vs guide 3.0 min/epoch -> 27.0h estimate)",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    generate_hardware_report()
