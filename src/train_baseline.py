"""Train the CIFAR-100 MobileNetV2 baseline using only ground-truth labels."""

import argparse
import math
from pathlib import Path

import torch
import yaml
from torch import nn

from src.dataset import make_loaders
from src.models.student import StudentModel
from src.trainer import fit_supervised, run_epoch
from src.utils import get_device, set_seed

ROOT = Path(__file__).resolve().parents[1]


def train_baseline(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text())
    model_config = config["model"]
    training = config["training"]
    dataset = config["dataset"].copy()
    if (
        config["method"] != "baseline"
        or model_config["architecture"] != "mobilenet_v2"
        or model_config["num_classes"] != 100
        or model_config["pretrained"] is not False
    ):
        raise ValueError("Expected a randomly initialized MobileNetV2 baseline with 100 classes.")
    if dataset.pop("name") != "cifar100":
        raise ValueError("Expected the CIFAR-100 dataset.")
    if (training["optimizer"], training["scheduler"]) != ("adamw", "cosine"):
        raise ValueError("Expected AdamW and the cosine scheduler.")

    epochs = training["epochs"]
    if epochs < 1:
        raise ValueError("Epoch count must be positive.")
    seed = training["seed"]
    set_seed(seed)
    device = get_device()
    checkpoint = ROOT / "checkpoints" / f"student_baseline_seed{seed}.pth"
    history_path = ROOT / "experiments" / config["experiment"] / "history.csv"

    train_loader, val_loader, test_loader = make_loaders(seed=seed, **dataset)
    del test_loader
    student = StudentModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=training["lr"], weight_decay=training["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(
        f"{config['experiment']} | device={device} | train={len(train_loader.dataset)} "
        f"| validation={len(val_loader.dataset)} | epochs={epochs}",
        flush=True,
    )
    best_epoch, best_loss, best_accuracy = fit_supervised(
        student, train_loader, val_loader, criterion, device, optimizer, scheduler,
        epochs=epochs,
        checkpoint=checkpoint,
        history_path=history_path,
        lr_columns=("lr",),
    )

    del optimizer, scheduler, student
    student = StudentModel()
    student.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    loss, accuracy = run_epoch(student.to(device), val_loader, criterion, device)
    if accuracy != best_accuracy or not math.isclose(loss, best_loss, rel_tol=1e-5):
        raise RuntimeError("Reloaded checkpoint does not reproduce its validation metrics.")
    print(
        f"Verified best checkpoint: {checkpoint} | epoch={best_epoch} | "
        f"validation loss={loss:.6f} | validation accuracy={accuracy:.2%}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.yaml")
    train_baseline(parser.parse_args().config)


if __name__ == "__main__":
    main()
