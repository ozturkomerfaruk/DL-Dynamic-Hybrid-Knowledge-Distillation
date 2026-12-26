"""Build and verify the CIFAR-100 data loaders."""

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_loaders(
    batch_size: int = 32,
    seed: int = 42,
    *,
    root: str | Path = DATA_ROOT,
    image_size: int = 64,
    val_size: float = 0.1,
    split_seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    download: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return train, validation, and test loaders in that order.

    The split seed selects the train and validation samples. The training seed
    controls how the train loader shuffles those samples.
    """
    preprocessing = [
        transforms.Resize((image_size, image_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        *preprocessing,
    ])
    eval_transform = transforms.Compose(preprocessing)

    # The archive contains both splits. Separate datasets keep augmentation out of validation.
    train_data = datasets.CIFAR100(
        root, train=True, transform=train_transform, download=download
    )
    val_data = datasets.CIFAR100(root, train=True, transform=eval_transform)
    test_data = datasets.CIFAR100(root, train=False, transform=eval_transform)

    train_indices, val_indices = train_test_split(
        np.arange(len(train_data)),
        test_size=val_size,
        random_state=split_seed,
        stratify=train_data.targets,
    )
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    train_loader = DataLoader(
        Subset(train_data, train_indices.tolist()),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **loader_options,
    )
    val_loader = DataLoader(
        Subset(val_data, val_indices.tolist()), shuffle=False, **loader_options
    )
    test_loader = DataLoader(test_data, shuffle=False, **loader_options)
    return train_loader, val_loader, test_loader


def main() -> None:
    """Check the guide's default split and one batch from each loader."""
    train_loader, val_loader, test_loader = make_loaders()
    train_indices = train_loader.dataset.indices
    val_indices = val_loader.dataset.indices
    if not np.array_equal(np.sort(train_indices + val_indices), np.arange(50_000)):
        raise RuntimeError("Train and validation must partition the original training split.")
    print("Train and validation partition the original training split.")

    for name, loader, per_class in (
        ("Train", train_loader, 450),
        ("Validation", val_loader, 50),
        ("Test", test_loader, 100),
    ):
        dataset = loader.dataset
        if isinstance(dataset, Subset):
            targets = np.asarray(dataset.dataset.targets)[dataset.indices]
        else:
            targets = dataset.targets

        classes, counts = np.unique(targets, return_counts=True)
        if not np.array_equal(classes, np.arange(100)) or not np.all(counts == per_class):
            raise RuntimeError(f"Unexpected class distribution in {name}.")

        images, labels = next(iter(loader))
        if images.shape != (32, 3, 64, 64) or labels.shape != (32,):
            raise RuntimeError(f"Unexpected batch shape in {name}.")
        if images.dtype != torch.float32 or labels.dtype != torch.long:
            raise RuntimeError(f"Unexpected batch dtypes in {name}.")
        if not torch.all((labels >= 0) & (labels < 100)):
            raise RuntimeError(f"Unexpected label range in {name}.")

        print(f"{name}: {len(dataset):,} images, {len(classes)} classes, {per_class} per class")
        print(f"  Images: {tuple(images.shape)} {images.dtype}")
        print(f"  Labels: {tuple(labels.shape)} {labels.dtype}")
        print(f"  First batch label range: {labels.min().item()}–{labels.max().item()}")


if __name__ == "__main__":
    main()
