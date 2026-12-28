"""Presentation-ready local web demo for live CIFAR-100 Teacher vs Student inference & Grad-CAM."""

from __future__ import annotations

import argparse
import base64
from collections.abc import Sequence
import csv
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import random
import threading
import time
from typing import Any
import webbrowser

import matplotlib
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import datasets, transforms

from evaluate import load_cifar100_metadata
from src.dataset import DATA_ROOT, IMAGENET_MEAN, IMAGENET_STD
from src.evaluator import load_model_for_eval
from src.explainability import denormalize_image, generate_gradcam
from src.metrics import count_parameters, model_size_mb
from src.utils import get_device

ROOT = Path(__file__).resolve().parent

DEFAULT_MODELS: tuple[tuple[str, str, str, str, str, bool], ...] = (
    (
        "feature_best",
        "E3 Feature KD",
        "MobileNetV2 · seed=123 · %59,01 Test",
        "student",
        "checkpoints/feature_seed123.pth",
        True,
    ),
    (
        "attention",
        "E4 Attention KD",
        "MobileNetV2 · Adaptörsüz · %57,17 Test",
        "student",
        "checkpoints/attention_seed42.pth",
        True,
    ),
    (
        "baseline",
        "E1 Baseline",
        "MobileNetV2 · KD Yok · %56,02 Test",
        "student",
        "checkpoints/student_baseline_seed42.pth",
        True,
    ),
    (
        "hybrid_dynamic",
        "E6 Dynamic Hybrid",
        "MobileNetV2 · Entropi · %56,58 Test",
        "student",
        "checkpoints/hybrid_dynamic_seed42.pth",
        True,
    ),
    (
        "response",
        "E2 Response KD",
        "MobileNetV2 · Soft Target · %56,87 Test",
        "student",
        "checkpoints/response_seed42.pth",
        False,
    ),
    (
        "hybrid_fixed",
        "E5 Fixed Hybrid",
        "MobileNetV2 · Eşit Ağırlık · %57,20 Test",
        "student",
        "checkpoints/hybrid_fixed_seed42.pth",
        False,
    ),
    (
        "teacher",
        "E0 Teacher",
        "ResNet34 · 21,34M · %75,96 Test",
        "teacher",
        "checkpoints/teacher_best.pth",
        True,
    ),
)

CATEGORY_LABELS: dict[str, str] = {
    "all_correct": "Hepsi Doğru",
    "teacher_correct_baseline_wrong": "KD Kurtardı",
    "dynamic_correct_baseline_wrong": "Dynamic Doğru",
    "dynamic_wrong": "Hata Analizi",
}

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((64, 64), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


@dataclass
class LoadedModel:
    """In-memory trained model ready for synchronized live inference and Grad-CAM."""

    key: str
    title: str
    badge: str
    model_type: str
    checkpoint: str
    in_quick_compare: bool
    parameters: int
    size_mb: float
    model: nn.Module


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def preprocess_pil_image(image: Image.Image) -> tuple[torch.Tensor, np.ndarray]:
    """Convert a PIL image to the model's (3, 64, 64) normalized tensor + RGB preview."""
    rgb = image.convert("RGB")
    tensor = EVAL_TRANSFORM(rgb)
    preview_rgb = denormalize_image(tensor)
    return tensor, preview_rgb


def _encode_png_base64(arr_float01: np.ndarray, *, display_size: int = 192) -> str:
    uint8 = np.clip(arr_float01 * 255.0, 0, 255).astype(np.uint8)
    pil = Image.fromarray(uint8, mode="RGB").resize(
        (display_size, display_size), resample=Image.Resampling.BICUBIC
    )
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_pil_thumbnail(pil_img: Image.Image, *, size: int = 120) -> str:
    thumb = pil_img.convert("RGB").resize((size, size), resample=Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    thumb.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_cam_overlay_base64(
    preview_rgb: np.ndarray,
    cam: np.ndarray,
    *,
    alpha: float = 0.45,
    display_size: int = 192,
) -> str:
    """Blend a [0, 1] Grad-CAM map onto a [0, 1] RGB array and return a PNG data URL."""
    cmap = matplotlib.colormaps["jet"]
    heat_rgb = cmap(np.clip(cam, 0.0, 1.0))[..., :3].astype(np.float32)
    blended = (1.0 - alpha) * preview_rgb.astype(np.float32) + alpha * heat_rgb
    return _encode_png_base64(blended, display_size=display_size)


def load_curated_cases(cases_csv: Path) -> list[dict[str, Any]]:
    """Read curated Phase 22 test case indices and labels from results/gradcam_cases.csv."""
    if not cases_csv.exists():
        return []
    cases: list[dict[str, Any]] = []
    with cases_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            cat = row.get("category", "")
            cases.append(
                {
                    "test_index": int(row["test_index"]),
                    "category": cat,
                    "tag": CATEGORY_LABELS.get(cat, cat),
                }
            )
    return cases


class DemoEngine:
    """Holds loaded trained models and CIFAR-100 test split for fast local presentation serving."""

    def __init__(
        self,
        *,
        device: torch.device | None = None,
        root: Path = ROOT,
        data_root: Path = DATA_ROOT,
        model_specs: Sequence[tuple[str, str, str, str, str, bool]] = DEFAULT_MODELS,
        test_dataset: Any | None = None,
        load_test_dataset: bool = True,
    ) -> None:
        self.device = get_device() if device is None else device
        self.root = root
        self.data_root = data_root
        self._lock = threading.Lock()

        meta = load_cifar100_metadata(data_root)
        self.class_names: list[str] = (
            meta["fine_names"] if meta else [f"class_{i}" for i in range(100)]
        )
        self.coarse_names: list[str] = meta.get("coarse_names", [])
        self.fine_to_coarse: dict[int, int] = meta.get("fine_to_coarse", {})
        self.curated_cases = load_curated_cases(root / "results" / "gradcam_cases.csv")

        self.models: list[LoadedModel] = []
        self.models_by_key: dict[str, LoadedModel] = {}
        for key, title, badge, model_type, rel_ckpt, in_quick in model_specs:
            ckpt_path = Path(rel_ckpt)
            if not ckpt_path.is_absolute():
                ckpt_path = root / ckpt_path
            if not ckpt_path.exists():
                continue
            model = load_model_for_eval(model_type, ckpt_path, self.device)
            entry = LoadedModel(
                key=key,
                title=title,
                badge=badge,
                model_type=model_type,
                checkpoint=str(ckpt_path.relative_to(root)) if ckpt_path.is_relative_to(root) else str(ckpt_path),
                in_quick_compare=in_quick,
                parameters=count_parameters(model),
                size_mb=model_size_mb(ckpt_path),
                model=model,
            )
            self.models.append(entry)
            self.models_by_key[key] = entry

        if not self.models:
            raise FileNotFoundError(
                f"No trained checkpoints found under {root / 'checkpoints'}. Train a model first."
            )

        # Warm up forward pass on target device so first presentation click is snappy.
        dummy = torch.zeros(1, 3, 64, 64, device=self.device)
        with torch.no_grad():
            for entry in self.models:
                entry.model(dummy)
        _sync_device(self.device)

        self.test_dataset: Any | None = test_dataset
        self.indices_by_class: dict[int, list[int]] = {}
        if self.test_dataset is None and load_test_dataset and (data_root / "cifar-100-python").exists():
            self.test_dataset = datasets.CIFAR100(root=data_root, train=False, download=False)

        if self.test_dataset is not None:
            targets = getattr(self.test_dataset, "targets", None)
            if targets is not None:
                for idx, cls in enumerate(targets):
                    self.indices_by_class.setdefault(int(cls), []).append(idx)
            else:
                for idx in range(len(self.test_dataset)):
                    _, cls = self.test_dataset[idx]
                    self.indices_by_class.setdefault(int(cls), []).append(idx)

    def select_models(self, mode: str) -> list[LoadedModel]:
        normalized = mode.strip().lower()
        if normalized == "student_only":
            if "feature_best" in self.models_by_key:
                return [self.models_by_key["feature_best"]]
            students = [m for m in self.models if m.model_type == "student"]
            return students[:1] if students else self.models[:1]
        if normalized == "all":
            return list(self.models)
        quick = [m for m in self.models if m.in_quick_compare]
        return quick if quick else list(self.models)

    def info(self) -> dict[str, Any]:
        return {
            "device": str(self.device),
            "has_test_dataset": self.test_dataset is not None,
            "test_dataset_size": len(self.test_dataset) if self.test_dataset is not None else 0,
            "curated_count": len(self.curated_cases),
            "class_names": self.class_names,
            "models": [
                {
                    "key": m.key,
                    "title": m.title,
                    "badge": m.badge,
                    "model_type": m.model_type,
                    "checkpoint": m.checkpoint,
                    "parameters": m.parameters,
                    "size_mb": round(m.size_mb, 2),
                    "in_quick_compare": m.in_quick_compare,
                }
                for m in self.models
            ],
        }

    def _build_gallery_item(self, test_index: int, *, tag: str | None = None) -> dict[str, Any]:
        assert self.test_dataset is not None
        pil_img, label = self.test_dataset[test_index]
        cls = int(label)
        coarse_name = (
            self.coarse_names[self.fine_to_coarse[cls]]
            if cls in self.fine_to_coarse and self.coarse_names
            else None
        )
        return {
            "test_index": int(test_index),
            "class_id": cls,
            "class_name": self.class_names[cls],
            "coarse_name": coarse_name,
            "tag": tag,
            "thumbnail_png": _encode_pil_thumbnail(pil_img, size=120),
        }

    def get_gallery(
        self,
        *,
        kind: str = "curated",
        count: int = 12,
        class_id: int | None = None,
    ) -> dict[str, Any]:
        """Return a grid of unseen CIFAR-100 test thumbnails (curated, random, or per-class)."""
        if self.test_dataset is None:
            raise RuntimeError("CIFAR-100 test dataset is not available under data/cifar-100-python.")

        count = max(1, min(24, int(count)))
        items: list[dict[str, Any]] = []
        normalized = kind.strip().lower()

        if normalized == "curated" and self.curated_cases:
            for case in self.curated_cases:
                idx = case["test_index"]
                if 0 <= idx < len(self.test_dataset):
                    items.append(self._build_gallery_item(idx, tag=case["tag"]))
        elif normalized == "class" and class_id is not None:
            pool = self.indices_by_class.get(int(class_id), [])
            if not pool:
                raise ValueError(f"Unknown CIFAR-100 class_id: {class_id}.")
            chosen = random.sample(pool, k=min(count, len(pool)))
            for idx in chosen:
                items.append(self._build_gallery_item(idx))
        else:
            all_classes = list(self.indices_by_class.keys())
            if len(all_classes) >= count:
                chosen_classes = random.sample(all_classes, k=count)
                chosen = [random.choice(self.indices_by_class[c]) for c in chosen_classes]
            else:
                chosen = random.sample(range(len(self.test_dataset)), k=min(count, len(self.test_dataset)))
            for idx in chosen:
                items.append(self._build_gallery_item(idx))

        return {"kind": normalized, "count": len(items), "items": items}

    def predict_test_sample(
        self,
        *,
        test_index: int | None = None,
        class_id: int | None = None,
        mode: str = "quick",
        include_gradcam: bool = True,
    ) -> dict[str, Any]:
        if self.test_dataset is None:
            raise RuntimeError("CIFAR-100 test dataset is not available under data/cifar-100-python.")

        if test_index is not None:
            if not (0 <= test_index < len(self.test_dataset)):
                raise ValueError(f"test_index must be in [0, {len(self.test_dataset) - 1}].")
            idx = int(test_index)
        elif class_id is not None:
            pool = self.indices_by_class.get(int(class_id), [])
            if not pool:
                raise ValueError(f"Unknown CIFAR-100 class_id: {class_id}.")
            idx = random.choice(pool)
        else:
            idx = random.randrange(len(self.test_dataset))

        pil_img, label = self.test_dataset[idx]
        true_class_id = int(label)
        tensor, preview_rgb = preprocess_pil_image(pil_img)

        selected = self.select_models(mode)
        batch = tensor.unsqueeze(0).to(self.device)
        results: list[dict[str, Any]] = []
        t_total_start = time.perf_counter()

        with self._lock:
            for entry in selected:
                _sync_device(self.device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    logits, _ = entry.model(batch)
                    probs = torch.softmax(logits[0], dim=0)
                    top_probs, top_indices = torch.topk(probs, k=min(5, probs.numel()))
                _sync_device(self.device)
                infer_ms = (time.perf_counter() - t0) * 1000.0

                top5 = [
                    {
                        "class_id": int(i.item()),
                        "class_name": self.class_names[int(i.item())],
                        "probability": float(p.item()),
                    }
                    for p, i in zip(top_probs.cpu(), top_indices.cpu())
                ]
                pred_id = top5[0]["class_id"]

                cam_data_url: str | None = None
                gradcam_ms: float | None = None
                if include_gradcam:
                    t_cam = time.perf_counter()
                    cam = generate_gradcam(entry.model, tensor, pred_id, self.device, stage="stage2")
                    cam_data_url = render_cam_overlay_base64(preview_rgb, cam)
                    gradcam_ms = (time.perf_counter() - t_cam) * 1000.0

                results.append(
                    {
                        "key": entry.key,
                        "title": entry.title,
                        "badge": entry.badge,
                        "model_type": entry.model_type,
                        "checkpoint": entry.checkpoint,
                        "parameters": entry.parameters,
                        "size_mb": round(entry.size_mb, 2),
                        "predicted_class_id": pred_id,
                        "predicted_class_name": top5[0]["class_name"],
                        "confidence": top5[0]["probability"],
                        "top5": top5,
                        "inference_ms": round(infer_ms, 2),
                        "gradcam_ms": round(gradcam_ms, 2) if gradcam_ms is not None else None,
                        "gradcam_png": cam_data_url,
                        "is_correct": bool(pred_id == true_class_id),
                        "top5_correct": bool(any(item["class_id"] == true_class_id for item in top5)),
                    }
                )

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        coarse_name = (
            self.coarse_names[self.fine_to_coarse[true_class_id]]
            if true_class_id in self.fine_to_coarse and self.coarse_names
            else None
        )
        correct_count = sum(1 for r in results if r["is_correct"])
        return {
            "device": str(self.device),
            "mode": mode,
            "total_ms": round(total_ms, 2),
            "correct_count": correct_count,
            "model_count": len(results),
            "input_preview_png": _encode_png_base64(preview_rgb, display_size=240),
            "true_class_id": true_class_id,
            "true_class_name": self.class_names[true_class_id],
            "true_coarse_name": coarse_name,
            "test_index": idx,
            "results": results,
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Knowledge Distillation · Canlı Sunum Demosu</title>
<style>
  :root {
    --bg: #f5f7fb;
    --card: #ffffff;
    --subtle: #f1f5f9;
    --subtle-hover: #e2e8f0;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --ink: #0f172a;
    --ink-2: #334155;
    --muted: #64748b;
    --indigo: #4f46e5;
    --indigo-soft: #eef2ff;
    --indigo-border: #c7d2fe;
    --emerald: #059669;
    --emerald-soft: #ecfdf5;
    --emerald-border: #a7f3d0;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --amber-border: #fde68a;
    --rose: #e11d48;
    --rose-soft: #fff1f2;
    --rose-border: #fecdd3;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 8px 24px rgba(15, 23, 42, 0.04);
    --shadow-hover: 0 4px 12px rgba(15, 23, 42, 0.08), 0 12px 28px rgba(15, 23, 42, 0.06);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }

  /* Sticky Clean Top Navigation Bar */
  .topbar {
    position: sticky; top: 0; z-index: 30;
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--border);
  }
  .topbar-inner {
    max-width: 1440px; margin: 0 auto; padding: 12px 24px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-mark {
    width: 36px; height: 36px; border-radius: 10px;
    background: linear-gradient(135deg, #4f46e5, #0ea5e9);
    color: #fff; font-weight: 800; font-size: 0.92rem;
    display: grid; place-items: center; box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25);
  }
  .brand-title { font-size: 1.04rem; font-weight: 800; letter-spacing: -0.02em; color: var(--ink); }
  .brand-sub { font-size: 0.78rem; color: var(--muted); }

  .top-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; }

  /* Tactile Segmented Control (replaces clunky <select>) */
  .segmented {
    display: inline-flex; padding: 3px; border-radius: 11px;
    background: var(--subtle); border: 1px solid var(--border);
  }
  .seg-btn {
    border: none; background: transparent; color: var(--muted);
    padding: 7px 13px; border-radius: 8px; font-size: 0.82rem; font-weight: 600;
    cursor: pointer; transition: all 0.15s; white-space: nowrap;
  }
  .seg-btn:hover { color: var(--ink); }
  .seg-btn.active {
    background: var(--card); color: var(--ink);
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
  }

  /* Clean iOS-style Switch for Grad-CAM */
  .switch-wrap {
    display: inline-flex; align-items: center; gap: 9px;
    padding: 6px 12px; border-radius: 11px;
    background: var(--card); border: 1px solid var(--border);
    cursor: pointer; user-select: none; font-size: 0.82rem; font-weight: 600; color: var(--ink-2);
  }
  .switch-wrap:hover { border-color: var(--border-strong); }
  .switch-track {
    width: 36px; height: 20px; border-radius: 999px; background: #cbd5e1;
    position: relative; transition: background 0.18s;
  }
  .switch-thumb {
    width: 16px; height: 16px; border-radius: 50%; background: #ffffff;
    position: absolute; top: 2px; left: 2px; transition: transform 0.18s;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.22);
  }
  .switch-wrap input { display: none; }
  .switch-wrap input:checked + .switch-track { background: var(--indigo); }
  .switch-wrap input:checked + .switch-track .switch-thumb { transform: translateX(16px); }

  .device-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 11px; border-radius: 999px;
    background: var(--emerald-soft); border: 1px solid var(--emerald-border);
    color: var(--emerald); font-size: 0.78rem; font-weight: 700;
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--emerald); }

  /* Main 2-Column Studio Workspace */
  .workspace {
    max-width: 1440px; margin: 0 auto; padding: 20px 24px 48px;
    display: grid; grid-template-columns: 340px minmax(0, 1fr); gap: 22px;
    align-items: start;
  }
  @media (max-width: 1020px) {
    .workspace { grid-template-columns: 1fr; }
  }

  /* Left Sidebar: Image Picker */
  .sidebar {
    background: var(--card); border: 1px solid var(--border); border-radius: 18px;
    padding: 16px; box-shadow: var(--shadow);
    position: sticky; top: 76px;
  }
  @media (max-width: 1020px) { .sidebar { position: static; } }

  .sidebar-title {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 12px;
  }
  .sidebar-title h2 { margin: 0; font-size: 0.96rem; font-weight: 800; color: var(--ink); }
  .sidebar-count { font-size: 0.76rem; color: var(--muted); font-weight: 600; }

  .side-tabs {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px;
    padding: 3px; border-radius: 11px; background: var(--subtle); border: 1px solid var(--border);
    margin-bottom: 12px;
  }
  .side-tab {
    border: none; background: transparent; color: var(--muted);
    padding: 8px 6px; border-radius: 8px; font-size: 0.78rem; font-weight: 700;
    cursor: pointer; transition: all 0.15s;
  }
  .side-tab:hover { color: var(--ink); }
  .side-tab.active {
    background: var(--card); color: var(--indigo);
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.1);
  }

  .btn-action {
    width: 100%; border: none; border-radius: 10px; padding: 10px 14px;
    background: var(--indigo); color: #ffffff; font-size: 0.84rem; font-weight: 700;
    cursor: pointer; transition: all 0.15s; margin-bottom: 12px;
    display: inline-flex; align-items: center; justify-content: center; gap: 7px;
  }
  .btn-action:hover { background: #4338ca; }
  .btn-action:active { transform: scale(0.99); }
  .btn-action:disabled { opacity: 0.6; cursor: wait; }

  .search-input {
    width: 100%; padding: 9px 12px; border-radius: 10px;
    border: 1px solid var(--border-strong); background: var(--bg);
    color: var(--ink); font-size: 0.84rem; outline: none; margin-bottom: 10px;
  }
  .search-input:focus { border-color: var(--indigo); background: var(--card); }

  .class-list {
    display: flex; flex-direction: column; gap: 3px;
    max-height: calc(100vh - 285px); overflow-y: auto;
    padding-right: 4px;
  }
  @media (max-width: 1020px) { .class-list { max-height: 300px; } }
  .class-row {
    width: 100%; border: 1px solid transparent; background: transparent;
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 11px; border-radius: 9px;
    font-size: 0.86rem; font-weight: 600; color: var(--ink-2);
    text-align: left; cursor: pointer; transition: all 0.12s;
  }
  .class-row:hover { background: var(--subtle); color: var(--ink); }
  .class-row.selected {
    background: var(--indigo-soft); border-color: var(--indigo-border);
    color: var(--indigo); font-weight: 700;
  }
  .class-row-id {
    font-size: 0.72rem; color: var(--muted); font-weight: 500;
    font-variant-numeric: tabular-nums;
  }
  .class-row.selected .class-row-id { color: var(--indigo); }

  /* Crisp 3-Column Thumbnail Grid inside Sidebar */
  .thumb-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
    max-height: calc(100vh - 250px); overflow-y: auto; padding: 2px;
  }
  @media (max-width: 1020px) {
    .thumb-grid { grid-template-columns: repeat(auto-fill, minmax(96px, 1fr)); max-height: none; }
  }
  .thumb-card {
    background: var(--bg); border: 2px solid transparent; border-radius: 12px;
    padding: 5px; cursor: pointer; transition: all 0.14s; text-align: center;
  }
  .thumb-card:hover { background: var(--card); border-color: var(--indigo-border); transform: translateY(-1px); }
  .thumb-card.active {
    background: var(--indigo-soft); border-color: var(--indigo);
    box-shadow: 0 2px 8px rgba(79, 70, 229, 0.16);
  }
  .thumb-card img {
    width: 100%; aspect-ratio: 1 / 1; border-radius: 8px; display: block; object-fit: cover;
  }
  .thumb-name {
    font-size: 0.73rem; font-weight: 700; color: var(--ink); margin-top: 5px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .thumb-tag {
    font-size: 0.63rem; font-weight: 600; color: var(--indigo); margin-top: 1px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .thumb-idx { font-size: 0.64rem; color: var(--muted); }

  /* Right Main Stage */
  .main-stage { display: flex; flex-direction: column; gap: 18px; }

  /* Active Sample Summary Hero Card */
  .stage-hero {
    background: var(--card); border: 1px solid var(--border); border-radius: 18px;
    padding: 18px 20px; box-shadow: var(--shadow);
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 18px;
  }
  .sample-identity { display: flex; align-items: center; gap: 18px; }
  .sample-img-wrap {
    width: 112px; height: 112px; border-radius: 14px; overflow: hidden;
    border: 1px solid var(--border-strong); background: var(--subtle);
    box-shadow: var(--shadow-sm); flex-shrink: 0;
  }
  .sample-img-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .eyebrow {
    font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted);
  }
  .truth-title {
    margin: 2px 0 6px; font-size: 1.5rem; font-weight: 800; letter-spacing: -0.025em;
    color: var(--ink); display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  }
  .pill {
    display: inline-flex; align-items: center; gap: 5px; padding: 4px 10px;
    border-radius: 999px; font-size: 0.75rem; font-weight: 700;
  }
  .pill-indigo { background: var(--indigo-soft); color: var(--indigo); border: 1px solid var(--indigo-border); }
  .pill-emerald { background: var(--emerald-soft); color: var(--emerald); border: 1px solid var(--emerald-border); }
  .pill-amber { background: var(--amber-soft); color: var(--amber); border: 1px solid var(--amber-border); }
  .pill-muted { background: var(--subtle); color: var(--ink-2); border: 1px solid var(--border); }

  .meta-chips { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .nav-buttons { display: flex; gap: 8px; align-items: center; }
  .btn-soft {
    border: 1px solid var(--border-strong); background: var(--card); color: var(--ink);
    padding: 9px 14px; border-radius: 10px; font-size: 0.83rem; font-weight: 700;
    cursor: pointer; transition: all 0.14s; white-space: nowrap;
  }
  .btn-soft:hover { background: var(--subtle); border-color: var(--indigo); color: var(--indigo); }

  /* Model Comparison Cards Grid */
  .results-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(265px, 1fr)); gap: 16px;
  }
  .model-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 16px;
    padding: 16px; box-shadow: var(--shadow);
    display: flex; flex-direction: column; gap: 12px;
    transition: transform 0.15s, box-shadow 0.15s;
  }
  .model-card:hover { transform: translateY(-2px); box-shadow: var(--shadow-hover); }
  .model-card.featured {
    border-color: var(--emerald-border);
    box-shadow: 0 0 0 1px rgba(5, 150, 105, 0.12), var(--shadow);
  }
  .model-card.teacher {
    border-color: var(--indigo-border);
    background: linear-gradient(180deg, #fafbff 0%, #ffffff 42%);
  }

  .card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
  .role-badge {
    display: inline-block; font-size: 0.66rem; font-weight: 800; letter-spacing: 0.05em;
    text-transform: uppercase; padding: 2px 7px; border-radius: 6px; margin-bottom: 4px;
  }
  .role-best { background: var(--emerald-soft); color: var(--emerald); }
  .role-teacher { background: var(--indigo-soft); color: var(--indigo); }
  .role-student { background: var(--subtle); color: var(--muted); }
  .model-name { font-size: 1rem; font-weight: 800; color: var(--ink); letter-spacing: -0.01em; }
  .model-sub { font-size: 0.74rem; color: var(--muted); margin-top: 1px; }
  .ms-chip {
    background: var(--subtle); border: 1px solid var(--border); color: var(--ink-2);
    border-radius: 8px; padding: 4px 8px; font-size: 0.74rem; font-weight: 700;
    font-variant-numeric: tabular-nums; white-space: nowrap;
  }

  .verdict {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 10px 12px; border-radius: 12px; border: 1px solid var(--border);
  }
  .verdict.ok { background: var(--emerald-soft); border-color: var(--emerald-border); }
  .verdict.top5 { background: var(--amber-soft); border-color: var(--amber-border); }
  .verdict.bad { background: var(--rose-soft); border-color: var(--rose-border); }
  .pred-label { font-size: 1.06rem; font-weight: 800; color: var(--ink); }
  .verdict-tag { font-size: 0.72rem; font-weight: 800; padding: 3px 8px; border-radius: 6px; }
  .verdict-tag.ok { background: #ffffff; color: var(--emerald); }
  .verdict-tag.top5 { background: #ffffff; color: var(--amber); }
  .verdict-tag.bad { background: #ffffff; color: var(--rose); }

  .cam-section {
    display: flex; flex-direction: column; align-items: center; gap: 5px;
    padding: 8px; border-radius: 12px; background: var(--bg); border: 1px solid var(--border);
  }
  .cam-section img {
    width: 152px; height: 152px; border-radius: 10px; display: block;
    box-shadow: var(--shadow-sm);
  }
  .cam-note { font-size: 0.7rem; color: var(--muted); font-weight: 500; }

  .bars { display: flex; flex-direction: column; gap: 7px; }
  .bar-row { font-size: 0.8rem; }
  .bar-meta { display: flex; justify-content: space-between; margin-bottom: 3px; }
  .bar-cls { color: var(--ink-2); font-weight: 500; }
  .bar-cls.true { color: var(--emerald); font-weight: 800; }
  .bar-pct { color: var(--muted); font-weight: 600; font-variant-numeric: tabular-nums; }
  .bar-track { height: 7px; border-radius: 999px; background: var(--subtle); overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; background: #6366f1; transition: width 0.25s ease; }
  .bar-fill.true { background: var(--emerald); }

  .card-foot {
    margin-top: auto; padding-top: 9px; border-top: 1px solid var(--border);
    display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted); font-weight: 600;
  }
  .hidden { display: none !important; }
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-mark">KD</div>
      <div>
        <div class="brand-title">Knowledge Distillation · Canlı Sunum Demosu</div>
        <div class="brand-sub">CIFAR-100 · ResNet34 (21,3M) → MobileNetV2 (2,35M · 9,07× Sıkıştırma)</div>
      </div>
    </div>

    <div class="top-controls">
      <div class="segmented" role="group" aria-label="Model görünüm modu">
        <button class="seg-btn active" data-mode="quick">5 Model</button>
        <button class="seg-btn" data-mode="student_only">Tek Student</button>
        <button class="seg-btn" data-mode="all">Tüm 7 Model</button>
      </div>

      <label class="switch-wrap" title="Ara katman (stage2) Grad-CAM ısı haritasını aç/kapat">
        <input id="gradcamToggle" type="checkbox" checked />
        <span class="switch-track"><span class="switch-thumb"></span></span>
        <span>Grad-CAM</span>
      </label>

      <div id="deviceBadge" class="device-badge"><span class="dot"></span> Yükleniyor…</div>
    </div>
  </div>
</header>

<main class="workspace">
  <aside class="sidebar">
    <div class="sidebar-title">
      <h2>Test Görüntüsü Seç</h2>
      <span id="galleryCount" class="sidebar-count">10.000 test görüntüsü</span>
    </div>

    <div class="side-tabs">
      <button id="tabCurated" class="side-tab active">Öne Çıkanlar</button>
      <button id="tabRandom" class="side-tab">Rastgele 12</button>
      <button id="tabClasses" class="side-tab">100 Sınıf</button>
    </div>

    <button id="refreshRandomBtn" class="btn-action hidden">Yeni 12 Rastgele Görüntü Getir</button>

    <div id="classPanel" class="hidden">
      <input id="classSearch" class="search-input" type="text" placeholder="Sınıf ara (apple, bicycle, wolf…)" />
      <div id="classList" class="class-list"></div>
    </div>

    <div id="thumbGrid" class="thumb-grid"></div>
  </aside>

  <section class="main-stage">
    <div id="stageHero" class="stage-hero hidden">
      <div class="sample-identity">
        <div class="sample-img-wrap">
          <img id="activePreview" alt="Seçili CIFAR-100 test görüntüsü" />
        </div>
        <div>
          <div class="eyebrow">Seçili CIFAR-100 Test Görüntüsü · Gerçek Sınıf</div>
          <div class="truth-title">
            <span id="truthName">—</span>
            <span id="coarsePill" class="pill pill-indigo"></span>
          </div>
          <div class="meta-chips">
            <span id="scorePill" class="pill pill-emerald"></span>
            <span id="speedPill" class="pill pill-muted"></span>
            <span id="indexPill" class="pill pill-muted"></span>
          </div>
        </div>
      </div>

      <div class="nav-buttons">
        <button id="prevBtn" class="btn-soft" title="Önceki görüntü (Sol ok)">← Önceki</button>
        <button id="nextBtn" class="btn-soft" title="Sonraki görüntü (Sağ ok)">Sonraki →</button>
      </div>
    </div>

    <div id="resultsGrid" class="results-grid"></div>
  </section>
</main>

<script>
let currentMode = "quick";
let activeTab = "curated";
let galleryItems = [];
let activeIndex = null;
let selectedClassId = null;
let allSortedClasses = [];

const el = (id) => document.getElementById(id);

async function init() {
  const res = await fetch("/api/info");
  const info = await res.json();
  el("deviceBadge").innerHTML = `<span class="dot"></span> ${info.device.toUpperCase()} · ${info.models.length} Model`;

  allSortedClasses = info.class_names
    .map((name, id) => ({ id, name }))
    .sort((a, b) => a.name.localeCompare(b.name));

  renderClassList(allSortedClasses);
  el("classSearch").addEventListener("input", (e) => {
    const q = e.target.value.trim().toLowerCase();
    renderClassList(allSortedClasses.filter((c) => c.name.toLowerCase().includes(q)));
  });

  await loadGallery("curated", null, true);
}

function setSideTab(tab) {
  activeTab = tab;
  el("tabCurated").classList.toggle("active", tab === "curated");
  el("tabRandom").classList.toggle("active", tab === "random");
  el("tabClasses").classList.toggle("active", tab === "classes");
  el("refreshRandomBtn").classList.toggle("hidden", tab !== "random");
  el("classPanel").classList.toggle("hidden", tab !== "classes");
  el("thumbGrid").classList.toggle("hidden", tab === "classes");
  if (tab === "classes") {
    el("galleryCount").textContent = "100 sınıf · tıklayarak dene";
  }
}

function renderClassList(items) {
  const box = el("classList");
  box.innerHTML = "";
  for (const item of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "class-row" + (selectedClassId === item.id ? " selected" : "");
    btn.innerHTML = `<span>${item.name}</span><span class="class-row-id">#${item.id}</span>`;
    btn.onclick = () => {
      selectedClassId = item.id;
      renderClassList(items);
      evaluateClassSample(item.id);
    };
    box.appendChild(btn);
  }
}

async function evaluateClassSample(classId) {
  try {
    const res = await fetch("/api/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        class_id: classId,
        mode: currentMode,
        gradcam: el("gradcamToggle").checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Tahmin başarısız");
    activeIndex = data.test_index;
    renderResults(data);
  } catch (err) {
    alert("Hata: " + err.message);
  }
}

async function loadGallery(kind, classId = null, autoSelectFirst = false) {
  el("refreshRandomBtn").disabled = true;
  try {
    const res = await fetch("/api/gallery", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, count: 12, class_id: classId }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Galeri yüklenemedi");
    galleryItems = data.items;
    el("galleryCount").textContent = `${galleryItems.length} örnek listeleniyor`;
    renderThumbnails(galleryItems);
    if (autoSelectFirst && galleryItems.length > 0) {
      await evaluateSample(galleryItems[0].test_index);
    }
  } catch (err) {
    alert("Hata: " + err.message);
  } finally {
    el("refreshRandomBtn").disabled = false;
  }
}

function renderThumbnails(items) {
  const grid = el("thumbGrid");
  grid.innerHTML = "";
  for (const item of items) {
    const card = document.createElement("div");
    card.className = "thumb-card" + (activeIndex === item.test_index ? " active" : "");
    card.dataset.index = String(item.test_index);
    const subHtml = item.tag
      ? `<div class="thumb-tag" title="${item.tag}">${item.tag}</div>`
      : `<div class="thumb-idx">#${item.test_index}</div>`;
    card.innerHTML = `
      <img src="${item.thumbnail_png}" alt="${item.class_name}" />
      <div class="thumb-name" title="${item.class_name}">${item.class_name}</div>
      ${subHtml}
    `;
    card.onclick = () => evaluateSample(item.test_index);
    grid.appendChild(card);
  }
}

function highlightActiveThumb(testIndex) {
  activeIndex = testIndex;
  for (const node of el("thumbGrid").querySelectorAll(".thumb-card")) {
    node.classList.toggle("active", Number(node.dataset.index) === testIndex);
  }
}

function stepGallery(delta) {
  if (activeTab === "classes" && selectedClassId !== null) {
    evaluateClassSample(selectedClassId);
    return;
  }
  if (!galleryItems.length) return;
  const pos = galleryItems.findIndex((it) => it.test_index === activeIndex);
  const nextPos = pos < 0 ? 0 : (pos + delta + galleryItems.length) % galleryItems.length;
  evaluateSample(galleryItems[nextPos].test_index);
}

async function evaluateSample(testIndex) {
  highlightActiveThumb(testIndex);
  try {
    const res = await fetch("/api/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        test_index: testIndex,
        mode: currentMode,
        gradcam: el("gradcamToggle").checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Tahmin başarısız");
    highlightActiveThumb(data.test_index);
    renderResults(data);
  } catch (err) {
    alert("Hata: " + err.message);
  }
}

function renderResults(data) {
  el("stageHero").classList.remove("hidden");
  el("activePreview").src = data.input_preview_png;
  el("truthName").textContent = data.true_class_name;
  el("coarsePill").textContent = data.true_coarse_name ? data.true_coarse_name : `Sınıf #${data.true_class_id}`;

  const scorePill = el("scorePill");
  scorePill.textContent = `${data.correct_count} / ${data.model_count} Model Doğru`;
  scorePill.className = "pill " + (data.correct_count === data.model_count ? "pill-emerald" : "pill-amber");

  const fastestStudent = data.results
    .filter((r) => r.model_type === "student")
    .reduce((min, r) => Math.min(min, r.inference_ms), Infinity);
  el("speedPill").textContent = Number.isFinite(fastestStudent)
    ? `Student: ${fastestStudent.toFixed(1)} ms · Toplam: ${data.total_ms.toFixed(0)} ms`
    : `Toplam: ${data.total_ms.toFixed(0)} ms`;
  el("indexPill").textContent = `Test #${data.test_index}`;

  const grid = el("resultsGrid");
  grid.innerHTML = "";
  for (const r of data.results) {
    const card = document.createElement("article");
    const isBest = r.key === "feature_best";
    const isTeacher = r.model_type === "teacher";
    card.className = "model-card" + (isBest ? " featured" : (isTeacher ? " teacher" : ""));

    const roleHtml = isBest
      ? `<span class="role-badge role-best">En İyi Student</span>`
      : isTeacher
      ? `<span class="role-badge role-teacher">Referans Teacher</span>`
      : `<span class="role-badge role-student">Student</span>`;

    const state = r.is_correct ? "ok" : (r.top5_correct ? "top5" : "bad");
    const stateText = r.is_correct ? "DOĞRU" : (r.top5_correct ? "TOP-5'TE" : "YANLIŞ");

    const camHtml = r.gradcam_png
      ? `<div class="cam-section">
           <img src="${r.gradcam_png}" alt="Grad-CAM ${r.title}" />
           <div class="cam-note">Grad-CAM (stage2) · ${r.predicted_class_name} (${r.gradcam_ms} ms)</div>
         </div>`
      : "";

    const barsHtml = r.top5
      .map((item) => {
        const isTrue = item.class_id === data.true_class_id;
        const pct = (item.probability * 100).toFixed(1);
        return `
          <div class="bar-row">
            <div class="bar-meta">
              <span class="bar-cls ${isTrue ? "true" : ""}">${item.class_name}${isTrue ? " ✓" : ""}</span>
              <span class="bar-pct">%${pct}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${isTrue ? "true" : ""}" style="width:${Math.max(2, item.probability * 100)}%"></div>
            </div>
          </div>`;
      })
      .join("");

    const paramsM = (r.parameters / 1e6).toFixed(2).replace(".", ",");
    card.innerHTML = `
      <div class="card-head">
        <div>
          ${roleHtml}
          <div class="model-name">${r.title}</div>
          <div class="model-sub">${r.badge}</div>
        </div>
        <div class="ms-chip" title="Saf ileri geçiş çıkarım süresi">${r.inference_ms} ms</div>
      </div>

      <div class="verdict ${state}">
        <div class="pred-label">${r.predicted_class_name}</div>
        <span class="verdict-tag ${state}">${stateText}</span>
      </div>

      ${camHtml}
      <div class="bars">${barsHtml}</div>

      <div class="card-foot">
        <span>${paramsM}M parametre</span>
        <span>${r.size_mb} MiB</span>
      </div>
    `;
    grid.appendChild(card);
  }
}

for (const btn of document.querySelectorAll(".seg-btn")) {
  btn.onclick = () => {
    currentMode = btn.dataset.mode;
    for (const b of document.querySelectorAll(".seg-btn")) {
      b.classList.toggle("active", b === btn);
    }
    if (activeIndex !== null) evaluateSample(activeIndex);
  };
}

el("gradcamToggle").onchange = () => { if (activeIndex !== null) evaluateSample(activeIndex); };
el("tabCurated").onclick = () => { setSideTab("curated"); loadGallery("curated", null, true); };
el("tabRandom").onclick = () => { setSideTab("random"); loadGallery("random", null, true); };
el("tabClasses").onclick = () => {
  setSideTab("classes");
  if (selectedClassId === null && allSortedClasses.length > 0) {
    selectedClassId = allSortedClasses[0].id;
    renderClassList(allSortedClasses);
    evaluateClassSample(selectedClassId);
  }
};
el("refreshRandomBtn").onclick = () => loadGallery("random", null, true);
el("prevBtn").onclick = () => stepGallery(-1);
el("nextBtn").onclick = () => stepGallery(1);

document.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  if (e.key === "ArrowRight") stepGallery(1);
  if (e.key === "ArrowLeft") stepGallery(-1);
});

init();
</script>
</body>
</html>
"""


def make_handler(engine: DemoEngine) -> type[BaseHTTPRequestHandler]:
    class DemoRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/info":
                self._send_json(engine.info())
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                body = self._read_json()

                if self.path == "/api/gallery":
                    kind = str(body.get("kind", "curated"))
                    count = int(body.get("count", 12))
                    class_id = body.get("class_id")
                    result = engine.get_gallery(
                        kind=kind,
                        count=count,
                        class_id=None if class_id is None else int(class_id),
                    )
                    self._send_json(result)
                    return

                if self.path == "/api/sample":
                    mode = str(body.get("mode", "quick"))
                    include_gradcam = bool(body.get("gradcam", True))
                    class_id = body.get("class_id")
                    test_index = body.get("test_index")
                    result = engine.predict_test_sample(
                        test_index=None if test_index is None else int(test_index),
                        class_id=None if class_id is None else int(class_id),
                        mode=mode,
                        include_gradcam=include_gradcam,
                    )
                    self._send_json(result)
                    return

                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return DemoRequestHandler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open-browser", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    print("Loading trained checkpoints into memory...", flush=True)
    engine = DemoEngine()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(
        f"Demo ready on {url} | device={engine.device} | loaded={len(engine.models)} models "
        f"(Ctrl+C to stop)",
        flush=True,
    )
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
