"""Unified experiment runner for E0-E6 CIFAR-100 knowledge distillation runs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
import yaml

from src.dataset import DATA_ROOT, make_loaders
from src.losses import TrainingMethod, parse_training_method
from src.losses.feature_loss import DEFAULT_STAGES
from src.losses.hybrid_loss import (
    DEFAULT_FIXED_WEIGHTS,
    DEFAULT_RESPONSE_MAX,
    DEFAULT_RESPONSE_MIN,
)
from src.models.adapters import FeatureAdapters
from src.models.student import StudentModel
from src.models.teacher import TeacherModel
from src.train_teacher import load_frozen_teacher
from src.trainer import save_checkpoint, train_one_epoch, validate
from src.utils import get_device, get_mps_memory_mb, set_seed

ROOT = Path(__file__).resolve().parent
HISTORY_FIELDS = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "lr",
    "epoch_time",
)


@dataclass
class RunConfig:
    """Fully resolved configuration for a single E0-E6 training run."""

    method: str
    run: str
    seed: int = 42
    epochs: int = 30
    batch_size: int = 32
    lr: float = 0.001
    backbone_lr: float | None = None
    weight_decay: float = 0.0001
    temperature: float = 4.0
    lambda_kd: float = 1.0
    stages: tuple[str, ...] = DEFAULT_STAGES
    fixed_weights: tuple[float, float, float] = DEFAULT_FIXED_WEIGHTS
    response_min: float = DEFAULT_RESPONSE_MIN
    response_max: float = DEFAULT_RESPONSE_MAX
    teacher_checkpoint: str = "checkpoints/teacher_best.pth"
    teacher_pretrained: bool = True
    patience: int | None = None
    image_size: int = 64
    val_size: float = 0.1
    split_seed: int = 42
    num_workers: int = 0
    pin_memory: bool = False
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    checkpoint_dir: str = "checkpoints"
    experiment_dir: str = "experiments"
    log_interval: int | None = 250
    resume: bool = False
    overwrite: bool = False
    config_path: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["stages"] = list(self.stages)
        payload["fixed_weights"] = list(self.fixed_weights)
        return payload


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser supporting both YAML configs and direct flags."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML experiment config")
    parser.add_argument(
        "--method",
        choices=[m.value for m in TrainingMethod],
        default=None,
        help="Training method (required unless provided by --config)",
    )
    parser.add_argument("--run", default=None, help="Run name for checkpoints/<run>.pth and experiments/<run>/")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--lambda-kd", type=float, default=None)
    parser.add_argument("--stages", nargs="+", default=None)
    parser.add_argument("--fixed-weights", nargs=3, type=float, default=None, metavar=("WR", "WF", "WA"))
    parser.add_argument("--response-min", type=float, default=None)
    parser.add_argument("--response-max", type=float, default=None)
    parser.add_argument("--teacher-checkpoint", default=None)
    parser.add_argument("--no-teacher-pretrained", action="store_true", help="Disable ImageNet weights for teacher method")
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--experiment-dir", default="experiments")
    parser.add_argument("--log-interval", type=int, default=250)
    parser.add_argument("--resume", action="store_true", help="Resume from experiments/<run>/last_state.pt")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing run")
    return parser


def resolve_run_config(args: argparse.Namespace) -> RunConfig:
    """Merge optional YAML config with CLI flags, with CLI flags taking precedence."""
    yaml_data: dict[str, Any] = {}
    if args.config is not None:
        yaml_data = yaml.safe_load(args.config.read_text()) or {}

    model_cfg = yaml_data.get("model", {})
    teacher_cfg = yaml_data.get("teacher", {})
    dataset_cfg = yaml_data.get("dataset", {})
    dist_cfg = yaml_data.get("distillation", {})
    train_cfg = yaml_data.get("training", {})
    weights_cfg = dist_cfg.get("weights", {})
    dynamic_cfg = dist_cfg.get("dynamic_weights", {})

    method_raw = args.method if args.method is not None else yaml_data.get("method")
    if method_raw is None:
        raise ValueError("Provide --method or a --config YAML file containing 'method'.")
    method = parse_training_method(method_raw)

    seed = args.seed if args.seed is not None else int(train_cfg.get("seed", 42))
    if args.run is not None:
        run_name = args.run
    elif "experiment" in yaml_data:
        run_name = f"{yaml_data['experiment']}_{method.value}_seed{seed}"
    else:
        raise ValueError("Provide --run or a --config YAML file containing 'experiment'.")

    default_lr = train_cfg.get("fc_lr", train_cfg.get("lr", 0.001))
    lr = args.lr if args.lr is not None else float(default_lr)
    backbone_lr = (
        args.backbone_lr
        if args.backbone_lr is not None
        else (float(train_cfg["backbone_lr"]) if "backbone_lr" in train_cfg else None)
    )
    epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 30))
    batch_size = args.batch_size if args.batch_size is not None else int(dataset_cfg.get("batch_size", 32))
    weight_decay = (
        args.weight_decay if args.weight_decay is not None else float(train_cfg.get("weight_decay", 0.0001))
    )
    temperature = (
        args.temperature if args.temperature is not None else float(dist_cfg.get("temperature", 4.0))
    )
    lambda_kd = args.lambda_kd if args.lambda_kd is not None else float(dist_cfg.get("lambda_kd", 1.0))
    stages = tuple(args.stages if args.stages is not None else dist_cfg.get("stages", DEFAULT_STAGES))

    if args.fixed_weights is not None:
        fixed_weights = tuple(float(w) for w in args.fixed_weights)
    elif weights_cfg:
        fixed_weights = (
            float(weights_cfg["response"]),
            float(weights_cfg["feature"]),
            float(weights_cfg["attention"]),
        )
    else:
        fixed_weights = DEFAULT_FIXED_WEIGHTS

    response_min = (
        args.response_min
        if args.response_min is not None
        else float(dynamic_cfg.get("response_min", DEFAULT_RESPONSE_MIN))
    )
    response_max = (
        args.response_max
        if args.response_max is not None
        else float(dynamic_cfg.get("response_max", DEFAULT_RESPONSE_MAX))
    )
    teacher_checkpoint = (
        args.teacher_checkpoint
        if args.teacher_checkpoint is not None
        else str(teacher_cfg.get("checkpoint", "checkpoints/teacher_best.pth"))
    )
    teacher_pretrained = False if args.no_teacher_pretrained else bool(model_cfg.get("pretrained", True))
    patience = (
        args.patience
        if args.patience is not None
        else (int(train_cfg["early_stopping_patience"]) if "early_stopping_patience" in train_cfg else None)
    )

    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if lr <= 0 or (backbone_lr is not None and backbone_lr <= 0):
        raise ValueError("learning rates must be positive")
    if patience is not None and patience < 1:
        raise ValueError("patience must be >= 1")
    if args.max_train_samples is not None and args.max_train_samples < 1:
        raise ValueError("max_train_samples must be >= 1")
    if args.max_val_samples is not None and args.max_val_samples < 1:
        raise ValueError("max_val_samples must be >= 1")
    if args.resume and args.overwrite:
        raise ValueError("Cannot combine --resume and --overwrite.")

    return RunConfig(
        method=method.value,
        run=run_name,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        backbone_lr=backbone_lr,
        weight_decay=weight_decay,
        temperature=temperature,
        lambda_kd=lambda_kd,
        stages=stages,
        fixed_weights=fixed_weights,  # type: ignore[arg-type]
        response_min=response_min,
        response_max=response_max,
        teacher_checkpoint=teacher_checkpoint,
        teacher_pretrained=teacher_pretrained,
        patience=patience,
        image_size=int(dataset_cfg.get("image_size", 64)),
        val_size=float(dataset_cfg.get("val_size", 0.1)),
        split_seed=int(dataset_cfg.get("split_seed", 42)),
        num_workers=int(dataset_cfg.get("num_workers", 0)),
        pin_memory=bool(dataset_cfg.get("pin_memory", False)),
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        checkpoint_dir=args.checkpoint_dir,
        experiment_dir=args.experiment_dir,
        log_interval=args.log_interval if args.log_interval and args.log_interval > 0 else None,
        resume=args.resume,
        overwrite=args.overwrite,
        config_path=str(args.config) if args.config is not None else None,
    )


def _limit_loader(loader: DataLoader, max_samples: int | None, *, shuffle: bool, seed: int) -> DataLoader:
    if max_samples is None or max_samples >= len(loader.dataset):
        return loader
    subset = Subset(loader.dataset, list(range(max_samples)))
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        subset,
        batch_size=loader.batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
    )


def _atomic_save_object(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        torch.save(payload, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def _write_history(history: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, suffix=".csv", delete=False, newline="") as temporary:
        temp_path = Path(temporary.name)
        writer = csv.DictWriter(temporary, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def run_experiment(
    config: RunConfig,
    *,
    loaders: tuple[DataLoader, DataLoader] | None = None,
    device: torch.device | None = None,
    verify_best_checkpoint: bool = True,
) -> dict[str, Any]:
    """Execute or resume a full E0-E6 experiment and return its summary metrics."""
    method = parse_training_method(config.method)
    device = get_device() if device is None else device

    checkpoint_dir = _resolve_path(config.checkpoint_dir)
    result_dir = _resolve_path(config.experiment_dir) / config.run
    best_checkpoint_path = checkpoint_dir / f"{config.run}.pth"
    state_checkpoint_path = result_dir / "last_state.pt"
    history_path = result_dir / "history.csv"
    config_json_path = result_dir / "config.json"

    if not config.resume and not config.overwrite:
        existing = [p for p in (best_checkpoint_path, history_path, state_checkpoint_path) if p.exists()]
        if existing:
            raise FileExistsError(
                f"Run artifacts already exist ({existing[0]}). "
                "Use a new --run name, --resume, or --overwrite."
            )
    if config.resume and not state_checkpoint_path.exists():
        raise FileNotFoundError(f"Cannot resume: training state not found at {state_checkpoint_path}")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    if loaders is None:
        train_loader, val_loader, _ = make_loaders(
            batch_size=config.batch_size,
            seed=config.seed,
            root=DATA_ROOT,
            image_size=config.image_size,
            val_size=config.val_size,
            split_seed=config.split_seed,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            download=not (DATA_ROOT / "cifar-100-python").exists(),
        )
    else:
        train_loader, val_loader = loaders

    train_loader = _limit_loader(train_loader, config.max_train_samples, shuffle=True, seed=config.seed)
    val_loader = _limit_loader(val_loader, config.max_val_samples, shuffle=False, seed=config.seed)

    # Seed before model creation so every Student method shares identical initial MobileNetV2 weights.
    set_seed(config.seed)
    teacher: TeacherModel | None = None
    adapters: FeatureAdapters | None = None
    if method is TrainingMethod.TEACHER:
        model: torch.nn.Module = TeacherModel(pretrained=config.teacher_pretrained)
    else:
        model = StudentModel()
        if method.uses_teacher:
            teacher = load_frozen_teacher(_resolve_path(config.teacher_checkpoint), device)
        if method.uses_adapters:
            adapters = FeatureAdapters().to(device)

    model.to(device)

    if method is TrainingMethod.TEACHER:
        backbone_lr = config.backbone_lr if config.backbone_lr is not None else config.lr * 0.1
        backbone_params = [p for name, p in model.named_parameters() if not name.startswith("model.fc.")]
        optimizer_params: Any = [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": model.model.fc.parameters(), "lr": config.lr},
        ]
    else:
        optimizer_params = list(model.parameters())
        if adapters is not None:
            optimizer_params += list(adapters.parameters())

    optimizer = torch.optim.AdamW(optimizer_params, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    start_epoch = 1
    best_accuracy = -math.inf
    best_loss = math.inf
    best_epoch = 0
    history: list[dict[str, Any]] = []

    if config.resume:
        state = torch.load(state_checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        if adapters is not None and state.get("adapters") is not None:
            adapters.load_state_dict(state["adapters"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        completed_epochs = int(state["epoch"])
        if scheduler.T_max != config.epochs:
            base_lrs = list(state["scheduler"]["base_lrs"])
            eta_min = float(state["scheduler"].get("eta_min", 0.0))
            cos_factor = 0.5 * (1.0 + math.cos(math.pi * min(completed_epochs, config.epochs) / config.epochs))
            resumed_lrs = [eta_min + (base_lr - eta_min) * cos_factor for base_lr in base_lrs]
            for group, base_lr, lr_val in zip(optimizer.param_groups, base_lrs, resumed_lrs):
                group["initial_lr"] = base_lr
                group["lr"] = lr_val
            scheduler.T_max = config.epochs
            scheduler.last_epoch = completed_epochs
            scheduler._last_lr = resumed_lrs
        start_epoch = completed_epochs + 1
        best_accuracy = float(state["best_accuracy"])
        best_loss = float(state["best_loss"])
        best_epoch = int(state["best_epoch"])
        history = list(state["history"])

    config_json_path.write_text(json.dumps(config.to_json_dict(), indent=2) + "\n")

    print(
        f"run={config.run} | method={method.value} | device={device} | seed={config.seed} "
        f"| train={len(train_loader.dataset)} | val={len(val_loader.dataset)} "
        f"| epochs={start_epoch}..{config.epochs}",
        flush=True,
    )

    # Reset augmentation RNG after model & adapter construction so all Student methods see aligned streams.
    set_seed(config.seed + start_epoch - 1)
    for epoch in range(start_epoch, config.epochs + 1):
        started = time.perf_counter()
        current_lr = float(scheduler.get_last_lr()[-1])
        train_result = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            method=method,
            teacher=teacher,
            adapters=adapters,
            temperature=config.temperature,
            lambda_kd=config.lambda_kd,
            stages=config.stages,
            fixed_weights=config.fixed_weights,
            response_min=config.response_min,
            response_max=config.response_max,
            log_interval=config.log_interval,
        )
        val_result = validate(model, val_loader, device)
        epoch_time = time.perf_counter() - started

        improved = val_result["accuracy"] > best_accuracy
        if improved:
            save_checkpoint(model, best_checkpoint_path)
            best_accuracy = val_result["accuracy"]
            best_loss = val_result["loss"]
            best_epoch = epoch

        row = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "train_accuracy": train_result["accuracy"],
            "val_loss": val_result["loss"],
            "val_accuracy": val_result["accuracy"],
            "lr": current_lr,
            "epoch_time": epoch_time,
        }
        history.append(row)
        _write_history(history, history_path)

        scheduler.step()
        _atomic_save_object(
            {
                "epoch": epoch,
                "method": method.value,
                "best_accuracy": best_accuracy,
                "best_loss": best_loss,
                "best_epoch": best_epoch,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "adapters": (
                    {k: v.detach().cpu() for k, v in adapters.state_dict().items()}
                    if adapters is not None
                    else None
                ),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
            },
            state_checkpoint_path,
        )

        print(
            f"Epoch {epoch}/{config.epochs} | train loss={row['train_loss']:.4f}, "
            f"acc={row['train_accuracy']:.2%} | val loss={row['val_loss']:.4f}, "
            f"acc={row['val_accuracy']:.2%} | lr={current_lr:.6f} | {epoch_time:.1f}s"
            + (" | saved best" if improved else ""),
            flush=True,
        )

        if config.patience is not None and epoch - best_epoch >= config.patience:
            print(f"Early stopping after {config.patience} epochs without improvement.", flush=True)
            break

    del optimizer, scheduler, model, adapters, teacher

    verified_loss = best_loss
    verified_accuracy = best_accuracy
    if verify_best_checkpoint and best_checkpoint_path.exists():
        reloaded: torch.nn.Module = (
            TeacherModel(pretrained=False) if method is TrainingMethod.TEACHER else StudentModel()
        )
        reloaded.load_state_dict(torch.load(best_checkpoint_path, map_location="cpu", weights_only=True))
        verified = validate(reloaded.to(device), val_loader, device)
        verified_loss = verified["loss"]
        verified_accuracy = verified["accuracy"]
        if verified_accuracy != best_accuracy or not math.isclose(verified_loss, best_loss, rel_tol=1e-4, abs_tol=1e-4):
            raise RuntimeError("Reloaded best checkpoint does not reproduce its validation metrics.")
        print(
            f"Verified best checkpoint: {best_checkpoint_path} | epoch={best_epoch} | "
            f"val loss={verified_loss:.6f} | val acc={verified_accuracy:.2%}",
            flush=True,
        )

    return {
        "run": config.run,
        "method": method.value,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": verified_loss,
        "best_val_accuracy": verified_accuracy,
        "epochs_completed": len(history),
        "checkpoint": str(best_checkpoint_path),
        "history": str(history_path),
        "mps_allocated_mb": get_mps_memory_mb(),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    config = resolve_run_config(parser.parse_args(argv))
    run_experiment(config)


if __name__ == "__main__":
    main()
