"""Grad-CAM explainability and Teacher-Student spatial alignment analysis (Phase 22)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import load_cifar100_metadata
from src.dataset import DATA_ROOT, IMAGENET_MEAN, IMAGENET_STD, make_loaders
from src.evaluator import evaluate, load_model_for_eval
from src.utils import get_device

ROOT = Path(__file__).resolve().parents[1]
COMPARISON_MODELS: tuple[tuple[str, str, str, str], ...] = (
    ("teacher", "Teacher\n(ResNet34)", "teacher", "checkpoints/teacher_best.pth"),
    ("baseline", "Baseline\n(E1)", "student", "checkpoints/student_baseline_seed42.pth"),
    ("response", "Response KD\n(E2)", "student", "checkpoints/response_seed42.pth"),
    ("feature", "Feature KD\n(E3)", "student", "checkpoints/feature_seed42.pth"),
    ("attention", "Attention KD\n(E4)", "student", "checkpoints/attention_seed42.pth"),
    ("hybrid_fixed", "Fixed Hybrid\n(E5)", "student", "checkpoints/hybrid_fixed_seed42.pth"),
    ("hybrid_dynamic", "Dynamic Hybrid\n(E6)", "student", "checkpoints/hybrid_dynamic_seed42.pth"),
)


def generate_gradcam(
    model: nn.Module,
    image: torch.Tensor,
    class_index: int,
    device: torch.device,
    *,
    stage: str = "stage2",
    output_size: tuple[int, int] = (64, 64),
) -> np.ndarray:
    """Generate a normalized Grad-CAM heatmap in [0, 1] for `class_index` at `stage`.

    Matches Section 22.2 of the guide: computes gradient-weighted ReLU activation maps
    over `features[stage]` and bilinearly upsamples to `output_size`.
    """
    if image.ndim == 3:
        inp = image.unsqueeze(0)
    elif image.ndim == 4 and image.size(0) == 1:
        inp = image
    else:
        raise ValueError(f"Expected image shape (C, H, W) or (1, C, H, W), got {tuple(image.shape)}.")

    model.eval()
    model.zero_grad(set_to_none=True)

    with torch.enable_grad():
        inp = inp.detach().to(device).requires_grad_(True)
        logits, features = model(inp)
        if stage not in features:
            raise KeyError(f"Stage {stage!r} not found in model features {sorted(features)}.")
        num_classes = logits.size(1)
        if not (0 <= class_index < num_classes):
            raise ValueError(f"class_index must be in [0, {num_classes - 1}], got {class_index}.")

        activation = features[stage]
        activation.retain_grad()

        score = logits[0, class_index]
        score.backward()

        gradients = activation.grad
        if gradients is None:
            raise RuntimeError("Failed to capture gradients for Grad-CAM activation map.")

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().detach()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    model.zero_grad(set_to_none=True)
    return cam.cpu().numpy().astype(np.float32)


def cam_cosine_similarity(cam_a: np.ndarray, cam_b: np.ndarray) -> float:
    """Compute cosine similarity between two flattened non-negative Grad-CAM maps."""
    a = cam_a.astype(np.float64).ravel()
    b = cam_b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def cam_pearson_correlation(cam_a: np.ndarray, cam_b: np.ndarray) -> float:
    """Compute Pearson correlation between two flattened Grad-CAM maps."""
    a = cam_a.astype(np.float64).ravel()
    b = cam_b.astype(np.float64).ravel()
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a_c, b_c) / denom)


def denormalize_image(image: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized (3, H, W) tensor back to float RGB in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=image.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=image.dtype).view(3, 1, 1)
    rgb = (image.detach().cpu() * std + mean).clamp(0.0, 1.0)
    return rgb.permute(1, 2, 0).numpy()


def select_gradcam_cases(
    labels: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    confs_by_model: dict[str, np.ndarray],
    *,
    per_category: int = 2,
) -> list[dict[str, Any]]:
    """Select deterministic CIFAR-100 test indices covering all 4 Section 22.3 categories."""
    keys = list(preds_by_model.keys())
    n = len(labels)
    correct = {k: (preds_by_model[k] == labels) for k in keys}
    used: set[int] = set()

    def _pick(mask: np.ndarray, score: np.ndarray, category: str, category_label: str) -> list[dict[str, Any]]:
        candidates = [int(i) for i in np.flatnonzero(mask) if int(i) not in used]
        candidates.sort(key=lambda idx: float(score[idx]), reverse=True)
        chosen: list[dict[str, Any]] = []
        seen_classes: set[int] = set()
        for idx in candidates:
            cls = int(labels[idx])
            if cls in seen_classes:
                continue
            seen_classes.add(cls)
            used.add(idx)
            chosen.append(
                {
                    "category": category,
                    "category_label": category_label,
                    "test_index": idx,
                    "true_class": cls,
                }
            )
            if len(chosen) >= per_category:
                break
        return chosen

    t_conf = confs_by_model["teacher"]
    d_conf = confs_by_model["hybrid_dynamic"]
    f_conf = confs_by_model["feature"]

    all_ok = np.ones(n, dtype=bool)
    for k in keys:
        all_ok &= correct[k]

    cat1 = _pick(all_ok, t_conf + f_conf, "all_correct", "1. Tüm modeller doğru")

    # Category 2: Teacher correct, Baseline wrong (prefer cases where Feature KD recovers it)
    mask2_pref = correct["teacher"] & (~correct["baseline"]) & correct["feature"] & (~correct["hybrid_dynamic"])
    if int(mask2_pref.sum()) < per_category:
        mask2_pref = correct["teacher"] & (~correct["baseline"]) & correct["feature"]
    cat2 = _pick(
        mask2_pref,
        t_conf + f_conf,
        "teacher_correct_baseline_wrong",
        "2. Teacher doğru, Baseline yanlış",
    )

    # Category 3: Dynamic Hybrid correct, Baseline wrong
    mask3_pref = correct["hybrid_dynamic"] & (~correct["baseline"]) & correct["teacher"]
    if int(mask3_pref.sum()) < per_category:
        mask3_pref = correct["hybrid_dynamic"] & (~correct["baseline"])
    cat3 = _pick(
        mask3_pref,
        d_conf + t_conf,
        "dynamic_correct_baseline_wrong",
        "3. Dynamic Hybrid doğru, Baseline yanlış",
    )

    # Category 4: Dynamic Hybrid fails (1 where Teacher & Feature succeed, 1 where all Students fail)
    mask4_a = (~correct["hybrid_dynamic"]) & correct["teacher"] & correct["feature"]
    mask4_b = (~correct["hybrid_dynamic"]) & (~correct["baseline"]) & (~correct["feature"]) & correct["teacher"]
    cat4: list[dict[str, Any]] = []
    if per_category >= 2 and int(mask4_a.sum()) > 0 and int(mask4_b.sum()) > 0:
        cat4.extend(_pick(mask4_a, t_conf + f_conf, "dynamic_wrong", "4. Dynamic Hybrid yanlış")[:1])
        # pick 1 from mask4_b
        orig_per = per_category
        candidates_b = [int(i) for i in np.flatnonzero(mask4_b) if int(i) not in used]
        candidates_b.sort(key=lambda idx: float(t_conf[idx]), reverse=True)
        for idx in candidates_b:
            if int(labels[idx]) not in {c["true_class"] for c in cat4}:
                used.add(idx)
                cat4.append(
                    {
                        "category": "dynamic_wrong",
                        "category_label": "4. Dynamic Hybrid yanlış",
                        "test_index": idx,
                        "true_class": int(labels[idx]),
                    }
                )
                break
        _ = orig_per
    else:
        cat4 = _pick(~correct["hybrid_dynamic"], t_conf, "dynamic_wrong", "4. Dynamic Hybrid yanlış")

    return cat1 + cat2 + cat3 + cat4


def select_stratified_test_indices(labels: np.ndarray, per_class: int = 2) -> list[int]:
    """Deterministically pick `per_class` test indices from every CIFAR-100 class."""
    indices: list[int] = []
    for cls in sorted(set(int(x) for x in labels)):
        cls_indices = np.flatnonzero(labels == cls)
        indices.extend(int(i) for i in cls_indices[:per_class])
    return indices


def plot_gradcam_grid(
    cases: Sequence[dict[str, Any]],
    images_rgb: dict[int, np.ndarray],
    cams_by_case: dict[tuple[int, str], np.ndarray],
    preds_by_model: dict[str, np.ndarray],
    fine_names: Sequence[str],
    output_path: Path,
) -> None:
    """Plot a multi-row visual Grad-CAM comparison across original RGB and all 7 models."""
    n_rows = len(cases)
    n_cols = 1 + len(COMPARISON_MODELS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.15, n_rows * 2.25))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Görüntü\n(Gerçek Sınıf)"] + [title for _, title, _, _ in COMPARISON_MODELS]

    for row_idx, case in enumerate(cases):
        test_idx = case["test_index"]
        true_cls = case["true_class"]
        true_name = fine_names[true_cls]
        rgb = images_rgb[test_idx]
        teacher_cam = cams_by_case[(test_idx, "teacher")]

        # Column 0: original image + category badge
        ax0 = axes[row_idx, 0]
        ax0.imshow(rgb)
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_ylabel(
            f"{case['category_label']}\n#{test_idx} · {true_name}",
            fontsize=8.0,
            fontweight="bold",
            rotation=0,
            ha="right",
            va="center",
            labelpad=8,
        )
        if row_idx == 0:
            ax0.set_title(col_titles[0], fontsize=9.5, fontweight="bold", pad=8)

        for col_offset, (key, _, _, _) in enumerate(COMPARISON_MODELS, start=1):
            ax = axes[row_idx, col_offset]
            cam = cams_by_case[(test_idx, key)]
            pred_cls = int(preds_by_model[key][test_idx])
            pred_name = fine_names[pred_cls]
            is_ok = pred_cls == true_cls
            sim = cam_cosine_similarity(teacher_cam, cam) if key != "teacher" else 1.0

            ax.imshow(rgb)
            ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])

            border_color = "#2f855a" if is_ok else "#c53030"
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2.0)

            mark = "OK" if is_ok else "X"
            caption = f"[{mark}] {pred_name}" if key == "teacher" else f"[{mark}] {pred_name}\ncos={sim:.2f}"
            ax.set_xlabel(caption, fontsize=7.3, color=border_color, labelpad=3)
            if row_idx == 0:
                ax.set_title(col_titles[col_offset], fontsize=9.5, fontweight="bold", pad=8)

    fig.suptitle(
        "Faz 22 · Grad-CAM Uzamsal Karşılaştırma (stage2, hedef = gerçek sınıf, seed=42)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.08, 0.0, 1.0, 0.975))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_alignment_summary(
    alignment_rows: Sequence[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot mean Teacher-vs-Student Grad-CAM cosine similarity and Pearson correlation (95% CI)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9.8, 4.8))

    labels = [r["label"] for r in alignment_rows]
    cos_means = [r["cosine_mean"] for r in alignment_rows]
    cos_cis = [1.96 * r["cosine_std"] / np.sqrt(max(1, r["samples"])) for r in alignment_rows]
    pear_means = [r["pearson_mean"] for r in alignment_rows]
    pear_cis = [1.96 * r["pearson_std"] / np.sqrt(max(1, r["samples"])) for r in alignment_rows]

    x = np.arange(len(labels))
    width = 0.36
    b1 = ax.bar(
        x - width / 2, cos_means, width, yerr=cos_cis, capsize=4,
        label="Cosine Similarity (Ort ± %95 GA)", color="#2b6cb0", edgecolor="#1a365d",
    )
    b2 = ax.bar(
        x + width / 2, pear_means, width, yerr=pear_cis, capsize=4,
        label="Pearson Correlation (Ort ± %95 GA)", color="#2f855a", edgecolor="#1c4532",
    )

    for bar, val, ci in zip(b1, cos_means, cos_cis):
        ax.text(bar.get_x() + bar.get_width() / 2, val + ci + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, val, ci in zip(b2, pear_means, pear_cis):
        ax.text(bar.get_x() + bar.get_width() / 2, val + ci + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.0, 0.66)
    ax.set_ylabel("Teacher (ResNet34) Grad-CAM Benzerliği")
    ax.set_title("200 Tabakalı CIFAR-100 Test Görüntüsünde Teacher–Student Grad-CAM Hizalaması (stage2)")
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_gradcam_analysis(
    *,
    results_dir: Path = ROOT / "results",
    per_category: int = 2,
    alignment_per_class: int = 2,
    stage: str = "stage2",
) -> dict[str, Any]:
    """Run full Phase 22 Grad-CAM visual comparison and 200-image Teacher alignment study."""
    device = get_device()
    _, _, test_loader = make_loaders(
        batch_size=32,
        root=DATA_ROOT,
        download=not (DATA_ROOT / "cifar-100-python").exists(),
    )
    test_dataset = test_loader.dataset
    metadata = load_cifar100_metadata(DATA_ROOT)
    fine_names = metadata["fine_names"]

    models: dict[str, nn.Module] = {}
    preds_by_model: dict[str, np.ndarray] = {}
    confs_by_model: dict[str, np.ndarray] = {}
    labels_ref: np.ndarray | None = None

    print(f"Collecting test predictions for 7 models (seed=42) on {device}...", flush=True)
    for key, _, model_type, rel_ckpt in COMPARISON_MODELS:
        model = load_model_for_eval(model_type, ROOT / rel_ckpt, device)
        res = evaluate(model, test_loader, device, return_details=True)
        models[key] = model
        preds_by_model[key] = res["predictions"]
        confs_by_model[key] = res["confidences"]
        if labels_ref is None:
            labels_ref = res["labels"]

    assert labels_ref is not None
    cases = select_gradcam_cases(labels_ref, preds_by_model, confs_by_model, per_category=per_category)

    # Generate Grad-CAM maps for all selected visual comparison cases.
    images_rgb: dict[int, np.ndarray] = {}
    cams_by_case: dict[tuple[int, str], np.ndarray] = {}
    case_rows: list[dict[str, Any]] = []

    for case in cases:
        idx = case["test_index"]
        true_cls = case["true_class"]
        img_tensor, true_check = test_dataset[idx]
        assert int(true_check) == true_cls
        images_rgb[idx] = denormalize_image(img_tensor)

        for key, _, _, _ in COMPARISON_MODELS:
            cams_by_case[(idx, key)] = generate_gradcam(
                models[key], img_tensor, true_cls, device, stage=stage
            )

        t_cam = cams_by_case[(idx, "teacher")]
        row: dict[str, Any] = {
            "category": case["category"],
            "test_index": idx,
            "true_class_id": true_cls,
            "true_class_name": fine_names[true_cls],
        }
        for key, _, _, _ in COMPARISON_MODELS:
            pred_cls = int(preds_by_model[key][idx])
            row[f"{key}_pred"] = fine_names[pred_cls]
            row[f"{key}_correct"] = int(pred_cls == true_cls)
            if key != "teacher":
                row[f"{key}_cos_to_teacher"] = f"{cam_cosine_similarity(t_cam, cams_by_case[(idx, key)]):.4f}"
        case_rows.append(row)

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = results_dir / "figures"
    grid_path = figures_dir / "gradcam_comparison.png"
    plot_gradcam_grid(cases, images_rgb, cams_by_case, preds_by_model, fine_names, grid_path)

    cases_csv = results_dir / "gradcam_cases.csv"
    with cases_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(case_rows[0].keys()))
        writer.writeheader()
        writer.writerows(case_rows)

    # Quantitative spatial alignment across stratified subset (2 per class = 200 images).
    strat_indices = select_stratified_test_indices(labels_ref, per_class=alignment_per_class)
    print(f"Computing Teacher-vs-Student Grad-CAM alignment over {len(strat_indices)} stratified test images...", flush=True)
    student_keys = [
        ("baseline", "Baseline (E1)"),
        ("response", "Response KD (E2)"),
        ("feature", "Feature KD (E3)"),
        ("attention", "Attention KD (E4)"),
        ("hybrid_fixed", "Fixed Hybrid (E5)"),
        ("hybrid_dynamic", "Dynamic Hybrid (E6)"),
    ]
    cos_scores: dict[str, list[float]] = {k: [] for k, _ in student_keys}
    pear_scores: dict[str, list[float]] = {k: [] for k, _ in student_keys}

    for idx in strat_indices:
        img_tensor, true_cls = test_dataset[idx]
        t_cam = generate_gradcam(models["teacher"], img_tensor, int(true_cls), device, stage=stage)
        for key, _ in student_keys:
            s_cam = generate_gradcam(models[key], img_tensor, int(true_cls), device, stage=stage)
            cos_scores[key].append(cam_cosine_similarity(t_cam, s_cam))
            pear_scores[key].append(cam_pearson_correlation(t_cam, s_cam))

    alignment_rows: list[dict[str, Any]] = []
    for key, label in student_keys:
        c_arr = np.asarray(cos_scores[key], dtype=np.float64)
        p_arr = np.asarray(pear_scores[key], dtype=np.float64)
        alignment_rows.append(
            {
                "method": key,
                "label": label,
                "samples": len(strat_indices),
                "cosine_mean": float(c_arr.mean()),
                "cosine_std": float(c_arr.std(ddof=1)),
                "pearson_mean": float(p_arr.mean()),
                "pearson_std": float(p_arr.std(ddof=1)),
            }
        )
        print(
            f"  {label:20s} | Cosine={c_arr.mean():.4f} ± {c_arr.std(ddof=1):.4f} | "
            f"Pearson={p_arr.mean():.4f} ± {p_arr.std(ddof=1):.4f}",
            flush=True,
        )

    alignment_csv = results_dir / "gradcam_alignment_summary.csv"
    with alignment_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=("method", "label", "samples", "cosine_mean", "cosine_std", "pearson_mean", "pearson_std"),
        )
        writer.writeheader()
        for row in alignment_rows:
            writer.writerow(
                {
                    "method": row["method"],
                    "label": row["label"],
                    "samples": row["samples"],
                    "cosine_mean": f"{row['cosine_mean']:.6f}",
                    "cosine_std": f"{row['cosine_std']:.6f}",
                    "pearson_mean": f"{row['pearson_mean']:.6f}",
                    "pearson_std": f"{row['pearson_std']:.6f}",
                }
            )

    alignment_fig = figures_dir / "gradcam_alignment.png"
    plot_alignment_summary(alignment_rows, alignment_fig)

    summary_json = results_dir / "gradcam_summary.json"
    summary_json.write_text(
        json.dumps({"stage": stage, "cases": case_rows, "alignment": alignment_rows}, indent=2) + "\n"
    )
    print(f"Saved Grad-CAM figures & tables under {results_dir}", flush=True)
    return {
        "grid_figure": str(grid_path),
        "alignment_figure": str(alignment_fig),
        "cases_csv": str(cases_csv),
        "alignment_csv": str(alignment_csv),
        "alignment": alignment_rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-category", type=int, default=2)
    parser.add_argument("--alignment-per-class", type=int, default=2)
    parser.add_argument("--stage", default="stage2", choices=("stage2", "stage3"))
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_gradcam_analysis(
        results_dir=args.results_dir,
        per_category=args.per_category,
        alignment_per_class=args.alignment_per_class,
        stage=args.stage,
    )


if __name__ == "__main__":
    main()
