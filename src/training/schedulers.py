"""
Learning rate scheduler utilities.
"""

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    StepLR,
    ReduceLROnPlateau,
    SequentialLR,
    LinearLR,
)


def build_scheduler(
    optimizer: Optimizer,
    config,
) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Build learning rate scheduler from config.

    Supports:
        - cosine: CosineAnnealingLR with optional warmup
        - step: StepLR with configurable step_size and gamma
        - plateau: ReduceLROnPlateau (requires val loss monitoring)
    """
    sched_cfg = config.scheduler
    train_cfg = config.training
    scheduler_type = sched_cfg.get("type", "cosine")
    warmup_epochs = sched_cfg.get("warmup_epochs", 3)
    total_epochs = train_cfg.get("epochs", 50)

    # Main scheduler
    if scheduler_type == "cosine":
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=1e-7,
        )
    elif scheduler_type == "step":
        main_scheduler = StepLR(
            optimizer,
            step_size=sched_cfg.get("step_size", 10),
            gamma=sched_cfg.get("gamma", 0.5),
        )
    elif scheduler_type == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            patience=sched_cfg.get("patience", 5),
            factor=sched_cfg.get("factor", 0.5),
            min_lr=1e-7,
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    # Add warmup
    if warmup_epochs > 0:
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.1,  # Increased from 0.01 for better early convergence
            total_iters=warmup_epochs,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_epochs],
        )
        return scheduler

    return main_scheduler


def build_optimizer(model: torch.nn.Module, config) -> Optimizer:
    """Build optimizer from config."""
    train_cfg = config.training
    opt_name = train_cfg.get("optimizer", "adamw").lower()
    lr = train_cfg.get("learning_rate", 1e-4)
    wd = train_cfg.get("weight_decay", 0.01)

    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "sgd":
        momentum = train_cfg.get("momentum", 0.9)
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=wd
        )
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")
