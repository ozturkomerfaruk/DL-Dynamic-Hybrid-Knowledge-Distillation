"""Fine-tune the ResNet34 teacher and verify its best CIFAR-100 checkpoint."""

import argparse
import math
from pathlib import Path

import torch
import yaml
from torch import nn

from src.dataset import make_loaders
from src.models.teacher import TeacherModel
from src.trainer import fit_supervised, run_epoch, save_checkpoint
from src.utils import get_device, set_seed

__all__ = ["load_frozen_teacher", "main", "run_epoch", "save_checkpoint", "train_teacher"]

ROOT = Path(__file__).resolve().parents[1]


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
    best_epoch, best_loss, best_accuracy = fit_supervised(
        teacher, train_loader, val_loader, criterion, device, optimizer, scheduler,
        epochs=epochs,
        checkpoint=checkpoint,
        history_path=history_path,
        lr_columns=("backbone_lr", "fc_lr"),
        patience=patience,
    )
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
