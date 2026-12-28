"""Model efficiency metrics: parameter counts, compression ratio, size, inference speed, and KRR."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from src.evaluator import load_model_for_eval
from src.models.adapters import FeatureAdapters
from src.utils import get_device

ROOT = Path(__file__).resolve().parents[1]
SEED42_STUDENT_CHECKPOINTS: tuple[tuple[str, str, str], ...] = (
    ("E1", "baseline", "checkpoints/student_baseline_seed42.pth"),
    ("E2", "response", "checkpoints/response_seed42.pth"),
    ("E3", "feature", "checkpoints/feature_seed42.pth"),
    ("E4", "attention", "checkpoints/attention_seed42.pth"),
    ("E5", "hybrid_fixed", "checkpoints/hybrid_fixed_seed42.pth"),
    ("E6", "hybrid_dynamic", "checkpoints/hybrid_dynamic_seed42.pth"),
)


def count_parameters(model: nn.Module, *, trainable_only: bool = False) -> int:
    """Count total (or trainable-only) scalar parameters in a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def compression_ratio(teacher_params: int, student_params: int) -> float:
    """Compute CR = N_teacher / N_student."""
    if teacher_params <= 0 or student_params <= 0:
        raise ValueError("Parameter counts must be strictly positive.")
    return float(teacher_params / student_params)


def parameter_reduction_pct(teacher_params: int, student_params: int) -> float:
    """Compute percentage parameter reduction from teacher to student."""
    if teacher_params <= 0 or student_params <= 0:
        raise ValueError("Parameter counts must be strictly positive.")
    return float((1.0 - student_params / teacher_params) * 100.0)


def model_size_mb(checkpoint_path: str | Path) -> float:
    """Return checkpoint file size on disk in MiB."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return float(path.stat().st_size / (1024**2))


def knowledge_recovery_rate(
    kd_accuracy: float,
    baseline_accuracy: float,
    teacher_accuracy: float,
) -> float:
    """Compute KRR = (Acc_KD - Acc_Baseline) / (Acc_Teacher - Acc_Baseline) * 100."""
    gap = teacher_accuracy - baseline_accuracy
    if math.isclose(gap, 0.0, abs_tol=1e-12):
        raise ValueError("Teacher and baseline accuracies must differ to compute KRR.")
    return float(((kd_accuracy - baseline_accuracy) / gap) * 100.0)


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def benchmark(
    model: nn.Module,
    device: torch.device,
    iterations: int = 100,
    *,
    warmup: int = 20,
    batch_size: int = 1,
    image_size: int = 64,
) -> float:
    """Measure average inference latency (ms per forward pass) matching Section 20.3."""
    if iterations < 1 or warmup < 0 or batch_size < 1 or image_size < 1:
        raise ValueError("iterations, batch_size, image_size must be >= 1 and warmup >= 0.")

    model.eval()
    images = torch.randn(batch_size, 3, image_size, image_size, device=device)
    for _ in range(warmup):
        model(images)
    _sync_device(device)

    start = time.perf_counter()
    for _ in range(iterations):
        model(images)
    _sync_device(device)
    duration = time.perf_counter() - start
    return float(duration / iterations * 1000.0)


@torch.no_grad()
def benchmark_detailed(
    model: nn.Module,
    device: torch.device,
    *,
    iterations: int = 100,
    warmup: int = 20,
    batch_size: int = 1,
    image_size: int = 64,
) -> dict[str, float]:
    """Measure per-iteration latency statistics (ms) and throughput (images/sec)."""
    if iterations < 1 or warmup < 0 or batch_size < 1 or image_size < 1:
        raise ValueError("iterations, batch_size, image_size must be >= 1 and warmup >= 0.")

    model.eval()
    images = torch.randn(batch_size, 3, image_size, image_size, device=device)
    for _ in range(warmup):
        model(images)
    _sync_device(device)

    timings_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        model(images)
        _sync_device(device)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    ms_per_image = mean_ms / batch_size
    throughput = float(1000.0 / ms_per_image)
    return {
        "batch_size": int(batch_size),
        "iterations": int(iterations),
        "warmup": int(warmup),
        "mean_batch_ms": mean_ms,
        "median_batch_ms": float(np.median(arr)),
        "p95_batch_ms": float(np.percentile(arr, 95)),
        "std_batch_ms": float(arr.std(ddof=1)) if iterations > 1 else 0.0,
        "ms_per_image": float(ms_per_image),
        "throughput_img_per_sec": throughput,
    }


def run_efficiency_benchmarks(
    *,
    teacher_checkpoint: Path = ROOT / "checkpoints/teacher_best.pth",
    student_checkpoints: Sequence[tuple[str, str, str]] = SEED42_STUDENT_CHECKPOINTS,
    results_dir: Path = ROOT / "results",
    iterations_b1: int = 200,
    iterations_b32: int = 100,
    warmup: int = 30,
) -> dict[str, Any]:
    """Verify inference equivalence across E1-E6 Students and benchmark Teacher vs Student."""
    results_dir.mkdir(parents=True, exist_ok=True)
    devices: list[torch.device] = [torch.device("cpu")]
    primary_device = get_device()
    if primary_device.type != "cpu":
        devices.insert(0, primary_device)

    teacher_cpu = load_model_for_eval("teacher", teacher_checkpoint, torch.device("cpu"))
    teacher_params = count_parameters(teacher_cpu)
    teacher_size = model_size_mb(teacher_checkpoint)

    # Verify all E1-E6 Student checkpoints load cleanly without adapters and have identical size/params.
    student_checks: list[dict[str, Any]] = []
    student_params_set: set[int] = set()
    student_sizes_set: set[int] = set()
    representative_student_ckpt: Path | None = None
    for exp_id, method, rel_path in student_checkpoints:
        ckpt_path = Path(rel_path)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        student_model = load_model_for_eval("student", ckpt_path, torch.device("cpu"))
        n_params = count_parameters(student_model)
        size_bytes = ckpt_path.stat().st_size
        student_params_set.add(n_params)
        student_sizes_set.add(size_bytes)
        student_checks.append(
            {
                "experiment": exp_id,
                "method": method,
                "checkpoint": str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
                "parameters": n_params,
                "size_mb": model_size_mb(ckpt_path),
                "size_bytes": size_bytes,
            }
        )
        if representative_student_ckpt is None:
            representative_student_ckpt = ckpt_path
        del student_model

    if len(student_params_set) != 1:
        raise RuntimeError(f"Expected identical Student parameter counts across E1-E6, got {student_params_set}.")

    student_params = next(iter(student_params_set))
    student_size = model_size_mb(representative_student_ckpt)  # type: ignore[arg-type]
    adapter_params = count_parameters(FeatureAdapters())
    cr = compression_ratio(teacher_params, student_params)
    reduction_pct = parameter_reduction_pct(teacher_params, student_params)
    size_ratio = float(teacher_size / student_size)

    benchmarks: dict[str, dict[str, Any]] = {"teacher": {}, "student": {}}
    for dev in devices:
        dev_name = dev.type
        teacher_dev = load_model_for_eval("teacher", teacher_checkpoint, dev)
        student_dev = load_model_for_eval("student", representative_student_ckpt, dev)  # type: ignore[arg-type]

        benchmarks["teacher"][dev_name] = {
            "batch_1": benchmark_detailed(
                teacher_dev, dev, iterations=iterations_b1, warmup=warmup, batch_size=1
            ),
            "batch_32": benchmark_detailed(
                teacher_dev, dev, iterations=iterations_b32, warmup=warmup, batch_size=32
            ),
        }
        benchmarks["student"][dev_name] = {
            "batch_1": benchmark_detailed(
                student_dev, dev, iterations=iterations_b1, warmup=warmup, batch_size=1
            ),
            "batch_32": benchmark_detailed(
                student_dev, dev, iterations=iterations_b32, warmup=warmup, batch_size=32
            ),
        }
        del teacher_dev, student_dev

    speedups: dict[str, dict[str, float]] = {}
    for dev in devices:
        dev_name = dev.type
        t_b1 = benchmarks["teacher"][dev_name]["batch_1"]["ms_per_image"]
        s_b1 = benchmarks["student"][dev_name]["batch_1"]["ms_per_image"]
        t_b32 = benchmarks["teacher"][dev_name]["batch_32"]["ms_per_image"]
        s_b32 = benchmarks["student"][dev_name]["batch_32"]["ms_per_image"]
        speedups[dev_name] = {
            "batch_1_speedup_x": float(t_b1 / s_b1),
            "batch_32_speedup_x": float(t_b32 / s_b32),
        }

    payload: dict[str, Any] = {
        "teacher": {
            "architecture": "ResNet34",
            "parameters": teacher_params,
            "checkpoint_size_mb": teacher_size,
        },
        "student": {
            "architecture": "MobileNetV2",
            "parameters": student_params,
            "checkpoint_size_mb": student_size,
            "identical_across_all_e1_e6_students": len(student_params_set) == 1 and len(student_sizes_set) == 1,
            "training_only_adapter_parameters": adapter_params,
        },
        "comparison": {
            "compression_ratio": cr,
            "parameter_reduction_pct": reduction_pct,
            "checkpoint_size_ratio": size_ratio,
            "speedups": speedups,
        },
        "benchmarks": benchmarks,
        "verified_student_checkpoints": student_checks,
    }

    json_path = results_dir / "efficiency_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")

    csv_path = results_dir / "efficiency_metrics.csv"
    csv_fields = (
        "model",
        "architecture",
        "parameters",
        "checkpoint_size_mb",
        "compression_ratio",
        "device",
        "batch_size",
        "mean_batch_ms",
        "median_batch_ms",
        "p95_batch_ms",
        "ms_per_image",
        "throughput_img_per_sec",
    )
    csv_rows: list[dict[str, Any]] = []
    for role, arch, n_params, size_mb, role_cr in (
        ("teacher", "ResNet34", teacher_params, teacher_size, 1.0),
        ("student", "MobileNetV2", student_params, student_size, cr),
    ):
        for dev in devices:
            dev_name = dev.type
            for batch_key in ("batch_1", "batch_32"):
                stats = benchmarks[role][dev_name][batch_key]
                csv_rows.append(
                    {
                        "model": role,
                        "architecture": arch,
                        "parameters": n_params,
                        "checkpoint_size_mb": f"{size_mb:.4f}",
                        "compression_ratio": f"{role_cr:.4f}",
                        "device": dev_name,
                        "batch_size": stats["batch_size"],
                        "mean_batch_ms": f"{stats['mean_batch_ms']:.4f}",
                        "median_batch_ms": f"{stats['median_batch_ms']:.4f}",
                        "p95_batch_ms": f"{stats['p95_batch_ms']:.4f}",
                        "ms_per_image": f"{stats['ms_per_image']:.4f}",
                        "throughput_img_per_sec": f"{stats['throughput_img_per_sec']:.2f}",
                    }
                )

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(
        f"Teacher (ResNet34):    {teacher_params:,} params | {teacher_size:.2f} MiB\n"
        f"Student (MobileNetV2): {student_params:,} params | {student_size:.2f} MiB "
        f"(verified identical across {len(student_checks)} E1-E6 checkpoints)\n"
        f"Compression Ratio:     {cr:.2f}x ({reduction_pct:.2f}% param reduction, {size_ratio:.2f}x smaller file)\n"
        f"Adapters (train-only): {adapter_params:,} params (0 at inference)",
        flush=True,
    )
    for dev in devices:
        dev_name = dev.type
        tb1 = benchmarks["teacher"][dev_name]["batch_1"]
        sb1 = benchmarks["student"][dev_name]["batch_1"]
        tb32 = benchmarks["teacher"][dev_name]["batch_32"]
        sb32 = benchmarks["student"][dev_name]["batch_32"]
        sp = speedups[dev_name]
        print(
            f"[{dev_name.upper()}] batch=1  | Teacher={tb1['ms_per_image']:.3f} ms/img "
            f"(med {tb1['median_batch_ms']:.3f}) | Student={sb1['ms_per_image']:.3f} ms/img "
            f"(med {sb1['median_batch_ms']:.3f}) | speedup={sp['batch_1_speedup_x']:.2f}x\n"
            f"[{dev_name.upper()}] batch=32 | Teacher={tb32['ms_per_image']:.3f} ms/img "
            f"({tb32['throughput_img_per_sec']:.1f} img/s) | Student={sb32['ms_per_image']:.3f} ms/img "
            f"({sb32['throughput_img_per_sec']:.1f} img/s) | speedup={sp['batch_32_speedup_x']:.2f}x",
            flush=True,
        )
    print(f"Saved: {json_path} and {csv_path}", flush=True)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations-b1", type=int, default=200)
    parser.add_argument("--iterations-b32", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_efficiency_benchmarks(
        results_dir=args.results_dir,
        iterations_b1=args.iterations_b1,
        iterations_b32=args.iterations_b32,
        warmup=args.warmup,
    )


if __name__ == "__main__":
    main()
