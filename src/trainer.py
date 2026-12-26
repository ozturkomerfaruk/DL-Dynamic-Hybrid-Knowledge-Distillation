"""Supervised training and validation shared by the CIFAR-100 experiments."""

import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader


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
