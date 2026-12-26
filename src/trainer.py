"""Training and validation loops shared across supervised and KD CIFAR-100 experiments."""

from collections.abc import Sequence
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.losses import TrainingMethod, compute_loss, parse_training_method
from src.losses.feature_loss import DEFAULT_STAGES
from src.losses.hybrid_loss import (
    DEFAULT_FIXED_WEIGHTS,
    DEFAULT_RESPONSE_MAX,
    DEFAULT_RESPONSE_MIN,
)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Return the sample-weighted loss and top-1 accuracy for one split."""
    training = optimizer is not None
    model.train(training)
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int32, device=device)
    examples = 0

    with torch.set_grad_enabled(training):
        for step, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits, _ = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = labels.numel()
            loss_sum += loss.detach() * batch_size
            correct += (logits.detach().argmax(dim=1) == labels).sum(dtype=torch.int32)
            examples += batch_size
            if training and step % 250 == 0:
                print(f"  Batch {step}/{len(loader)} | loss {loss_sum.item() / examples:.4f}", flush=True)

    return loss_sum.item() / examples, correct.item() / examples


def save_checkpoint(model: nn.Module, path: Path) -> None:
    """Replace the best weights only after successfully writing the new file."""
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    with NamedTemporaryFile(dir=path.parent, suffix=".pth", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def fit_supervised(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    epochs: int,
    checkpoint: Path,
    history_path: Path,
    lr_columns: tuple[str, ...],
    patience: int | None = None,
) -> tuple[int, float, float]:
    """Train from labels and return the best epoch, validation loss, and accuracy."""
    if checkpoint.exists() or history_path.exists():
        raise FileExistsError("Checkpoint or history already exists. Use a distinct experiment and checkpoint path.")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    best_accuracy = -math.inf
    best_epoch = 0
    best_loss = math.inf
    with history_path.open("x", newline="") as history:
        writer = csv.writer(history)
        writer.writerow([
            "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
            *lr_columns, "seconds",
        ])
        for epoch in range(1, epochs + 1):
            started = perf_counter()
            learning_rates = scheduler.get_last_lr()
            print(f"Epoch {epoch}/{epochs}", flush=True)
            train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}.")

            improved = val_accuracy > best_accuracy
            if improved:
                save_checkpoint(model, checkpoint)
                best_accuracy, best_loss, best_epoch = val_accuracy, val_loss, epoch

            seconds = perf_counter() - started
            writer.writerow([
                epoch, train_loss, train_accuracy, val_loss, val_accuracy,
                *learning_rates, seconds,
            ])
            history.flush()
            print(
                f"  train loss={train_loss:.4f}, accuracy={train_accuracy:.2%} | "
                f"val loss={val_loss:.4f}, accuracy={val_accuracy:.2%} | {seconds:.1f}s"
                + (" | saved best checkpoint" if improved else ""),
                flush=True,
            )
            scheduler.step()
            if patience is not None and epoch - best_epoch >= patience:
                print(f"Early stopping after {patience} epochs without improvement.", flush=True)
                break

    return best_epoch, best_loss, best_accuracy


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    method: str | TrainingMethod,
    teacher: nn.Module | None = None,
    adapters: nn.Module | None = None,
    temperature: float = 4.0,
    lambda_kd: float = 1.0,
    *,
    stages: Sequence[str] = DEFAULT_STAGES,
    fixed_weights: tuple[float, float, float] = DEFAULT_FIXED_WEIGHTS,
    response_min: float = DEFAULT_RESPONSE_MIN,
    response_max: float = DEFAULT_RESPONSE_MAX,
    log_interval: int | None = None,
) -> dict[str, float]:
    """Run one unified training epoch for any E0-E6 method and return loss and accuracy."""
    training_method = parse_training_method(method)
    if training_method.uses_teacher and teacher is None:
        raise ValueError(f"method '{training_method.value}' requires a teacher model")
    if training_method.uses_adapters and adapters is None:
        raise ValueError(f"method '{training_method.value}' requires feature adapters")

    model.train()
    if teacher is not None:
        teacher.eval()
    if adapters is not None:
        adapters.train()

    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int32, device=device)
    examples = 0

    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        teacher_logits = None
        teacher_features = None
        if training_method.uses_teacher and teacher is not None:
            with torch.no_grad():
                teacher_logits, teacher_features = teacher(images)

        student_logits, student_features = model(images)
        loss = compute_loss(
            method=training_method,
            student_logits=student_logits,
            labels=labels,
            student_features=student_features,
            teacher_logits=teacher_logits,
            teacher_features=teacher_features,
            adapters=adapters,
            temperature=temperature,
            lambda_kd=lambda_kd,
            stages=stages,
            fixed_weights=fixed_weights,
            response_min=response_min,
            response_max=response_max,
        )
        loss.backward()
        optimizer.step()

        batch_size = labels.numel()
        loss_sum += loss.detach() * batch_size
        correct += (student_logits.detach().argmax(dim=1) == labels).sum(dtype=torch.int32)
        examples += batch_size
        if log_interval is not None and log_interval > 0 and step % log_interval == 0:
            print(f"  Batch {step}/{len(loader)} | loss {loss_sum.item() / examples:.4f}", flush=True)

    if examples == 0:
        raise ValueError("loader must contain at least one example")

    epoch_loss = loss_sum.item() / examples
    if not math.isfinite(epoch_loss):
        raise RuntimeError(f"Non-finite training loss for method '{training_method.value}'.")

    return {
        "loss": epoch_loss,
        "accuracy": correct.item() / examples,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a model standalone with Cross-Entropy loss and top-1 accuracy."""
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int32, device=device)
    examples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits, _ = model(images)
        loss = F.cross_entropy(logits, labels)

        batch_size = labels.numel()
        loss_sum += loss.detach() * batch_size
        correct += (logits.detach().argmax(dim=1) == labels).sum(dtype=torch.int32)
        examples += batch_size

    if examples == 0:
        raise ValueError("loader must contain at least one example")

    return {
        "loss": loss_sum.item() / examples,
        "accuracy": correct.item() / examples,
    }
