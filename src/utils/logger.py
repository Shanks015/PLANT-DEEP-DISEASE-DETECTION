"""
Experiment logger: TensorBoard + stdout + metadata.

Provides a unified logging interface for the training loop.
"""

import json
import os
from datetime import datetime

import torch
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except (ImportError, Exception):
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None


class ExperimentLogger:
    """
    Unified experiment logger combining TensorBoard and stdout.

    Usage:
        logger = ExperimentLogger("logs", "baseline_resnet18", config)
        logger.log_scalar("train/loss", 0.5, step=100)
        logger.log_image("val/prediction", img_tensor, step=100)
        logger.info("Epoch 1 completed")
        logger.close()
    """

    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        config: dict | None = None,
    ):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_name = f"{experiment_name}_{timestamp}"
        self.log_path = os.path.join(log_dir, self.run_name)
        os.makedirs(self.log_path, exist_ok=True)

        # TensorBoard writer
        if TENSORBOARD_AVAILABLE:
            try:
                self.writer = SummaryWriter(log_dir=self.log_path)
            except Exception as e:
                print(f"[WARN] Failed to initialize TensorBoard: {e}")
                self.writer = None
        else:
            self.writer = None

        # Save run metadata
        metadata = {
            "experiment_name": experiment_name,
            "run_name": self.run_name,
            "timestamp": timestamp,
            "config": dict(config) if config else {},
        }
        # Try to get git hash
        try:
            import subprocess
            git_hash = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            ).decode().strip()
            metadata["git_commit"] = git_hash
        except Exception:
            metadata["git_commit"] = "N/A"

        meta_path = os.path.join(self.log_path, "metadata.json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        self.info(f"Experiment: {self.run_name}")
        self.info(f"TensorBoard logs: {self.log_path}")

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a scalar value to TensorBoard."""
        if self.writer:
            self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag: str, values: dict, step: int) -> None:
        """Log multiple scalars under the same main tag."""
        if self.writer:
            self.writer.add_scalars(main_tag, values, step)

    def log_image(self, tag: str, img_tensor: torch.Tensor, step: int) -> None:
        """Log an image tensor to TensorBoard (C, H, W)."""
        if self.writer:
            self.writer.add_image(tag, img_tensor, step)

    def log_images(
        self, tag: str, img_tensor: torch.Tensor, step: int
    ) -> None:
        """Log a batch of images to TensorBoard (N, C, H, W)."""
        if self.writer:
            self.writer.add_images(tag, img_tensor, step)

    def log_figure(self, tag: str, figure, step: int) -> None:
        """Log a matplotlib figure to TensorBoard."""
        if self.writer:
            self.writer.add_figure(tag, figure, step)

    def log_model_graph(
        self, model: torch.nn.Module, input_tensor: torch.Tensor
    ) -> None:
        """Log model architecture graph to TensorBoard."""
        try:
            if self.writer:
                self.writer.add_graph(model, input_tensor)
        except Exception as e:
            self.warning(f"Could not log model graph: {e}")

    def log_hyperparams(self, hparams: dict, metrics: dict) -> None:
        """Log hyperparameters and final metrics."""
        if self.writer:
            self.writer.add_hparams(hparams, metrics)

    def info(self, msg: str) -> None:
        """Print info message to stdout."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {msg}")

    def warning(self, msg: str) -> None:
        """Print warning message to stdout."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] [WARN] {msg}")

    def log_epoch(
        self,
        epoch: int,
        total_epochs: int,
        lr: float,
        train_metrics: dict,
        val_metrics: dict,
    ) -> None:
        """Log full epoch summary to TensorBoard + stdout."""
        # Log to TensorBoard
        for key, val in train_metrics.items():
            self.log_scalar(f"train/{key}", val, epoch)
        for key, val in val_metrics.items():
            self.log_scalar(f"val/{key}", val, epoch)
        self.log_scalar("learning_rate", lr, epoch)

        # Print to stdout
        train_loss = train_metrics.get("loss", 0)
        val_loss = val_metrics.get("loss", 0)
        val_acc = val_metrics.get("accuracy", 0)
        val_f1 = val_metrics.get("f1", 0)

        self.info(
            f"[Epoch {epoch:3d}/{total_epochs}]  "
            f"lr={lr:.6f}  "
            f"train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  "
            f"val_acc={val_acc:.4f}  "
            f"val_f1={val_f1:.4f}"
        )

    def close(self) -> None:
        """Flush and close the TensorBoard writer."""
        if self.writer:
            self.writer.flush()
            self.writer.close()
