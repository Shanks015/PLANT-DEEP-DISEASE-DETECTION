"""
Checkpoint save / load / resume utilities.

Checkpoint structure:
    {
        "epoch": int,
        "model_state_dict": OrderedDict,
        "optimizer_state_dict": dict,
        "scheduler_state_dict": dict | None,
        "best_metric": float,
        "config": dict,
    }
"""

import os
from pathlib import Path
import typing

import torch


def save_checkpoint(
    state: dict,
    filepath: str,
    is_best: bool = False,
    best_path: str | None = None,
) -> None:
    """
    Save training checkpoint.

    Args:
        state: dict with model_state_dict, optimizer_state_dict, etc.
        filepath: where to save (e.g. checkpoints/exp/last_checkpoint.pth)
        is_best: if True, also copy to best_path
        best_path: path for best checkpoint
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)

    if is_best and best_path:
        os.makedirs(os.path.dirname(best_path), exist_ok=True)
        torch.save(state, best_path)


def load_checkpoint(
    filepath: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: typing.Any | None = None,
    device: str = "cpu",
) -> tuple[int, float]:
    """
    Load checkpoint and restore states.

    Returns:
        (start_epoch, best_metric)
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    checkpoint = torch.load(filepath, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler and "scheduler_state_dict" in checkpoint:
        sched_state = checkpoint.get("scheduler_state_dict")
        if sched_state is not None:
            scheduler.load_state_dict(sched_state)

    start_epoch = checkpoint.get("epoch", 0) + 1  # resume from next epoch
    best_metric = checkpoint.get("best_metric", 0.0)

    print(f"  [OK] Resumed from checkpoint: epoch={start_epoch - 1}, "
          f"best_metric={best_metric:.4f}")

    return start_epoch, best_metric
