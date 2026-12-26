"""Utility helpers for reproducibility, device selection, and Apple MPS checks."""

from __future__ import annotations

import platform
import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch (CPU & MPS)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    """Return Apple Silicon MPS device if available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_mps_memory_mb() -> float | None:
    """Return currently allocated MPS memory in MB, or None if MPS is unavailable."""
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / (1024**2)
    return None


def check_environment(verbose: bool = True) -> dict[str, Any]:
    """Inspect PyTorch/MPS runtime and execute a small tensor smoke test on target device."""
    mps_built = torch.backends.mps.is_built()
    mps_available = torch.backends.mps.is_available()
    device = get_device()

    x = torch.rand(3, 3, device=device)
    y = (x @ x.T).sum().item()

    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "mps_built": mps_built,
        "mps_available": mps_available,
        "device": str(device),
        "tensor_test_sum": y,
        "mps_allocated_mb": get_mps_memory_mb(),
    }

    if verbose:
        print(f"Python:        {info['python_version']} ({info['machine']})")
        print(f"PyTorch:       {info['torch_version']}")
        print(f"MPS built:     {info['mps_built']}")
        print(f"MPS available: {info['mps_available']}")
        print(f"Device:        {info['device']}")
        print(f"Tensor test:   shape={tuple(x.shape)}, sum(x @ x.T)={y:.4f}")
        if info["mps_allocated_mb"] is not None:
            print(f"MPS allocated: {info['mps_allocated_mb']:.4f} MB")

    return info


if __name__ == "__main__":
    check_environment(verbose=True)
