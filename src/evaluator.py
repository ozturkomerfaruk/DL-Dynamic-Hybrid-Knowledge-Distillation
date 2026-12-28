"""Classification evaluation utilities for CIFAR-100 Teacher and Student models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.models.student import StudentModel
from src.models.teacher import TeacherModel


def load_model_for_eval(
    model_type: str,
    checkpoint_path: str | Path,
    device: torch.device,
) -> nn.Module:
    """Instantiate a Teacher or Student model, load weights cleanly, and switch to eval mode."""
    normalized = model_type.strip().lower()
    if normalized == "teacher":
        model: nn.Module = TeacherModel(pretrained=False)
    elif normalized == "student":
        model = StudentModel()
    else:
        raise ValueError(f"Unsupported model_type {model_type!r}; expected 'teacher' or 'student'.")

    state = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    num_classes: int = 100,
    return_details: bool = False,
) -> dict[str, Any]:
    """Compute top-1, macro precision/recall/F1, top-5 accuracy, CE loss, and confusion matrix.

    Matches Section 19.6 of the project guide while adding sample-weighted Cross-Entropy
    loss and optional per-sample prediction details for downstream Grad-CAM/error analysis.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    model.eval()
    all_labels: list[int] = []
    all_predictions: list[int] = []
    all_confidences: list[float] = []
    all_top5: list[list[int]] = []
    top5_correct = 0
    total_samples = 0
    loss_sum = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits, _ = model(images)

        batch_size = labels.size(0)
        batch_loss = F.cross_entropy(logits, labels, reduction="sum").item()
        loss_sum += batch_loss

        predictions = logits.argmax(dim=1)
        k = min(5, logits.size(1))
        top5 = logits.topk(k, dim=1).indices
        top5_correct += top5.eq(labels.unsqueeze(1)).any(dim=1).sum().item()
        total_samples += batch_size

        all_labels.extend(labels.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())
        if return_details:
            probs = torch.softmax(logits, dim=1)
            confidences = probs.gather(1, predictions.unsqueeze(1)).squeeze(1)
            all_confidences.extend(confidences.cpu().tolist())
            all_top5.extend(top5.cpu().tolist())

    if total_samples == 0:
        raise ValueError("Cannot evaluate on an empty DataLoader.")

    class_labels = list(range(num_classes))
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(all_labels, all_predictions)),
        "precision": float(
            precision_score(all_labels, all_predictions, average="macro", zero_division=0)
        ),
        "recall": float(
            recall_score(all_labels, all_predictions, average="macro", zero_division=0)
        ),
        "f1": float(
            f1_score(all_labels, all_predictions, average="macro", zero_division=0)
        ),
        "top5_accuracy": float(top5_correct / total_samples),
        "loss": float(loss_sum / total_samples),
        "num_samples": int(total_samples),
        "confusion_matrix": confusion_matrix(
            all_labels, all_predictions, labels=class_labels
        ),
    }
    if return_details:
        result["labels"] = np.asarray(all_labels, dtype=np.int64)
        result["predictions"] = np.asarray(all_predictions, dtype=np.int64)
        result["confidences"] = np.asarray(all_confidences, dtype=np.float32)
        result["top5_predictions"] = np.asarray(all_top5, dtype=np.int64)
    return result


def summarize_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str] | None = None,
    *,
    top_k_pairs: int = 10,
) -> dict[str, Any]:
    """Extract compact per-class recall extremes and top confused class pairs."""
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Expected a square confusion matrix, got shape {cm.shape}.")

    num_classes = cm.shape[0]
    names = class_names if class_names is not None else [str(i) for i in range(num_classes)]
    totals = cm.sum(axis=1)
    recalls = np.divide(
        np.diag(cm),
        totals,
        out=np.zeros(num_classes, dtype=np.float64),
        where=totals > 0,
    )

    ranked_indices = np.argsort(recalls)
    worst_classes = [
        {"class_id": int(idx), "class_name": names[int(idx)], "recall": float(recalls[int(idx)])}
        for idx in ranked_indices[:5]
    ]
    best_classes = [
        {"class_id": int(idx), "class_name": names[int(idx)], "recall": float(recalls[int(idx)])}
        for idx in ranked_indices[-5:][::-1]
    ]

    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    flat_order = np.argsort(off_diag.ravel())[::-1]
    top_pairs: list[dict[str, Any]] = []
    for flat_idx in flat_order[:top_k_pairs]:
        count = int(off_diag.ravel()[flat_idx])
        if count <= 0:
            break
        true_cls, pred_cls = divmod(int(flat_idx), num_classes)
        top_pairs.append(
            {
                "true_id": true_cls,
                "true_name": names[true_cls],
                "pred_id": pred_cls,
                "pred_name": names[pred_cls],
                "count": count,
            }
        )

    return {
        "best_classes": best_classes,
        "worst_classes": worst_classes,
        "top_confused_pairs": top_pairs,
    }
