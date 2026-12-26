"""Fine-tune the ResNet34 teacher and verify its best CIFAR-100 checkpoint."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import make_loaders
from src.models.teacher import TeacherModel
from src.utils import get_device, set_seed

ROOT = Path(__file__).resolve().parents[1]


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


def load_frozen_teacher(path: str | Path, device: torch.device) -> TeacherModel:
    """Load the trained teacher for evaluation or as a distillation target."""
    teacher = TeacherModel(pretrained=False)
    teacher.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return teacher.to(device).eval().requires_grad_(False)


def train_teacher(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text())
    model_config = config["model"]
    training = config["training"]
    dataset = config["dataset"].copy()
    if config["method"] != "teacher" or (model_config["architecture"], model_config["num_classes"]) != ("resnet34", 100):
        raise ValueError("Expected a ResNet34 teacher with 100 output classes.")
    if dataset.pop("name") != "cifar100":
        raise ValueError("Expected the CIFAR-100 dataset.")
    if (training["optimizer"], training["scheduler"]) != ("adamw", "cosine"):
        raise ValueError("Expected AdamW and the cosine scheduler.")

    epochs = training["epochs"]
    patience = training["early_stopping_patience"]
    if epochs < 1 or patience < 1:
        raise ValueError("Epoch count and early-stopping patience must be positive.")

    checkpoint = ROOT / config["checkpoint"]["path"]
    history_path = ROOT / "experiments" / config["experiment"] / "history.csv"
    if checkpoint.exists() or history_path.exists():
        raise FileExistsError("Checkpoint or history already exists. Use a distinct experiment and checkpoint path.")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    seed = training["seed"]
    set_seed(seed)
    device = get_device()
    train_loader, val_loader, test_loader = make_loaders(seed=seed, **dataset)
    del test_loader
    teacher = TeacherModel(pretrained=model_config["pretrained"]).to(device)
    criterion = nn.CrossEntropyLoss()
    backbone = [param for name, param in teacher.named_parameters() if not name.startswith("model.fc.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": training["backbone_lr"]},
            {"params": teacher.model.fc.parameters(), "lr": training["fc_lr"]},
        ],
        weight_decay=training["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(
        f"{config['experiment']} | device={device} | train={len(train_loader.dataset)} "
        f"| validation={len(val_loader.dataset)} | epochs={epochs}",
        flush=True,
    )
    best_accuracy = -math.inf
    best_epoch = 0
    best_loss = math.inf
    with history_path.open("x", newline="") as history:
        writer = csv.writer(history)
        writer.writerow([
            "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
            "backbone_lr", "fc_lr", "seconds",
        ])
        for epoch in range(1, epochs + 1):
            started = perf_counter()
            learning_rates = scheduler.get_last_lr()
            print(f"Epoch {epoch}/{epochs}", flush=True)
            train_loss, train_accuracy = run_epoch(teacher, train_loader, criterion, device, optimizer)
            val_loss, val_accuracy = run_epoch(teacher, val_loader, criterion, device)
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}.")

            improved = val_accuracy > best_accuracy
            if improved:
                save_checkpoint(teacher, checkpoint)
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
            if epoch - best_epoch >= patience:
                print(f"Early stopping after {patience} epochs without improvement.", flush=True)
                break

    del optimizer, scheduler, teacher
    frozen_teacher = load_frozen_teacher(checkpoint, device)
    verified_loss, verified_accuracy = run_epoch(frozen_teacher, val_loader, criterion, device)
    if verified_accuracy != best_accuracy or not math.isclose(verified_loss, best_loss, rel_tol=1e-5):
        raise RuntimeError("Reloaded checkpoint does not reproduce its validation metrics.")
    print(
        f"Verified best checkpoint: {checkpoint} | epoch={best_epoch} | "
        f"validation loss={verified_loss:.6f} | validation accuracy={verified_accuracy:.2%}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/teacher.yaml")
    train_teacher(parser.parse_args().config)


if __name__ == "__main__":
    main()
