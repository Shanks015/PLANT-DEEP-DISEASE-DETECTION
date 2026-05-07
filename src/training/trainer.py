"""
Main training loop with AMP, checkpointing, and TensorBoard logging.

Supports:
    - Mixed precision (FP16) training via torch.cuda.amp
    - Automatic checkpoint saving (last + best + periodic)
    - Resume from checkpoint
    - Multi-task training (classification + segmentation + severity + DANN)
    - Progress logging to stdout and TensorBoard
"""

import os
import time

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from ..evaluation.metrics import compute_classification_metrics
from ..models.dann import DANNModel
from ..training.losses import CombinedLoss
from ..utils.checkpoint import save_checkpoint, load_checkpoint
from ..utils.logger import ExperimentLogger


class Trainer:
    """
    Training orchestrator.

    Args:
        model: the neural network model
        optimizer: optimizer instance
        scheduler: LR scheduler instance
        criterion: loss function
        config: experiment configuration
        logger: ExperimentLogger instance
        device: torch device
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        criterion: CombinedLoss,
        config,
        logger: ExperimentLogger,
        device: torch.device = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.config = config
        self.logger = logger
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)

        # AMP setup
        self.amp_enabled = config.training.get("amp_enabled", True)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        # Gradient clipping
        self.grad_clip_norm = config.training.get("grad_clip_norm", 1.0)

        # Checkpoint config
        ckpt_cfg = config.checkpoint
        exp_name = config.experiment.get("name", "default")
        self.ckpt_dir = os.path.join(ckpt_cfg.get("save_dir", "checkpoints"), exp_name)
        self.save_every = ckpt_cfg.get("save_every_n_epochs", 5)
        self.monitor_metric = ckpt_cfg.get("monitor_metric", "val_f1")
        self.monitor_mode = ckpt_cfg.get("monitor_mode", "max")

        # DANN specific
        self.is_dann = isinstance(model, DANNModel)
        self.dann_warmup = config.model.get("dann", {}).get("warmup_epochs", 5)

        # State
        self.start_epoch = 0
        self.best_metric = 0.0 if self.monitor_mode == "max" else float("inf")
        self.global_step = 0

    def resume(self, checkpoint_path: str) -> None:
        """Resume training from a checkpoint."""
        self.start_epoch, self.best_metric = load_checkpoint(
            checkpoint_path,
            self.model,
            self.optimizer,
            self.scheduler,
            device=str(self.device),
        )
        self.logger.info(f"Resuming from epoch {self.start_epoch}")

    def fit(
        self,
        train_loader,
        val_loader,
        num_epochs: int | None = None,
    ) -> dict:
        """
        Run the full training loop.

        Returns:
            dict with best metrics
        """
        num_epochs = num_epochs or self.config.training.get("epochs", 50)
        total_epochs = self.start_epoch + num_epochs

        self.logger.info(
            f"Starting training: epochs {self.start_epoch + 1}->{total_epochs}, "
            f"device={self.device}, AMP={self.amp_enabled}"
        )

        for epoch in range(self.start_epoch, total_epochs):
            epoch_start = time.time()

            # Train one epoch
            train_metrics = self._train_one_epoch(train_loader, epoch, total_epochs)

            # Validate
            val_metrics = self._validate(val_loader, epoch)

            # Get current LR
            lr = self.optimizer.param_groups[0]["lr"]

            # Step scheduler
            if hasattr(self.scheduler, "step"):
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics.get("loss", 0))
                else:
                    self.scheduler.step()

            # Log epoch
            epoch_time = time.time() - epoch_start
            self.logger.log_epoch(epoch + 1, total_epochs, lr, train_metrics, val_metrics)
            self.logger.log_scalar("epoch_time", epoch_time, epoch + 1)

            # Check if best
            current_metric = val_metrics.get(
                self.monitor_metric.replace("val_", ""),
                val_metrics.get("f1", 0),
            )
            is_best = self._is_better(current_metric)
            if is_best:
                self.best_metric = current_metric
                self.logger.info(
                    f"  * New best {self.monitor_metric}: {current_metric:.4f}"
                )

            # Save checkpoints
            self._save_checkpoints(epoch + 1, is_best, val_metrics)

        self.logger.info(
            f"\nTraining complete. Best {self.monitor_metric}: {self.best_metric:.4f}"
        )
        return {"best_metric": self.best_metric}

    def _train_one_epoch(self, loader, epoch: int, total_epochs: int) -> dict:
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        num_batches = 0

        # DANN lambda scheduling
        lambda_val = 0.0
        if self.is_dann:
            lambda_val = self.model.get_lambda(epoch, total_epochs, self.dann_warmup)

        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}", leave=False)
        for batch in pbar:
            # Unpack batch (support both 3-element and 5-element tuples)
            images, labels, domains = batch[:3]
            masks = batch[3] if len(batch) > 3 else None
            severity = batch[4] if len(batch) > 4 else None

            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            domains = domains.to(self.device, non_blocking=True)
            if masks is not None:
                masks = masks.to(self.device, non_blocking=True)
            if severity is not None:
                severity = severity.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                # Forward pass
                if self.is_dann:
                    outputs = self.model(images, lambda_val=lambda_val)
                else:
                    outputs = self.model(images)

                # Build targets dict
                targets = {
                    "class_labels": labels, 
                    "domain_labels": domains
                }
                if masks is not None:
                    targets["seg_masks"] = masks
                if severity is not None:
                    targets["severity_labels"] = severity

                # Compute loss
                loss, loss_components = self.criterion(outputs, targets)

            # Backward pass with AMP
            self.scaler.scale(loss).backward()

            # Gradient clipping
            if self.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Track metrics
            running_loss += loss_components.get("total_loss", loss.item())
            num_batches += 1

            if "class_logits" in outputs:
                preds = outputs["class_logits"].argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            # Log step-level metrics
            self.global_step += 1
            if self.global_step % self.config.logging.get("log_every_n_steps", 10) == 0:
                for k, v in loss_components.items():
                    self.logger.log_scalar(f"train_step/{k}", v, self.global_step)

        # Compute epoch metrics
        metrics = {"loss": running_loss / max(num_batches, 1)}
        if all_preds:
            cls_metrics = compute_classification_metrics(all_labels, all_preds)
            metrics.update(cls_metrics)

        return metrics

    @torch.no_grad()
    def _validate(self, loader, epoch: int) -> dict:
        """Run validation."""
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        num_batches = 0

        for batch in loader:
            # Unpack batch
            images, labels, domains = batch[:3]
            masks = batch[3] if len(batch) > 3 else None
            severity = batch[4] if len(batch) > 4 else None

            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            domains = domains.to(self.device, non_blocking=True)
            if masks is not None:
                masks = masks.to(self.device, non_blocking=True)
            if severity is not None:
                severity = severity.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                if self.is_dann:
                    outputs = self.model(images, lambda_val=0.0)
                else:
                    outputs = self.model(images)

                # Build targets dict
                targets = {
                    "class_labels": labels, 
                    "domain_labels": domains
                }
                if masks is not None:
                    targets["seg_masks"] = masks
                if severity is not None:
                    targets["severity_labels"] = severity
                    
                loss, loss_components = self.criterion(outputs, targets)

            running_loss += loss_components.get("total_loss", loss.item())
            num_batches += 1

            if "class_logits" in outputs:
                preds = outputs["class_logits"].argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        metrics = {"loss": running_loss / max(num_batches, 1)}
        if all_preds:
            cls_metrics = compute_classification_metrics(all_labels, all_preds)
            metrics.update(cls_metrics)

        return metrics

    def _is_better(self, current: float) -> bool:
        """Check if current metric is better than best."""
        if self.monitor_mode == "max":
            return current > self.best_metric
        return current < self.best_metric

    def _save_checkpoints(self, epoch: int, is_best: bool, val_metrics: dict) -> None:
        """Save checkpoint files."""
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler else None
            ),
            "best_metric": self.best_metric,
            "config": dict(self.config),
            "val_metrics": val_metrics,
        }

        # Always save last
        last_path = os.path.join(self.ckpt_dir, "last_checkpoint.pth")
        best_path = os.path.join(self.ckpt_dir, "best_checkpoint.pth")
        save_checkpoint(state, last_path, is_best=is_best, best_path=best_path)

        # Periodic save
        if epoch % self.save_every == 0:
            epoch_path = os.path.join(self.ckpt_dir, f"model_epoch_{epoch}.pth")
            save_checkpoint(state, epoch_path)
