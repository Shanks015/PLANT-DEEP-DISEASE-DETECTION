"""
Main training entry point.

Usage:
    # Baseline training
    python scripts/train.py --config configs/baseline.yaml

    # With custom overrides
    python scripts/train.py --config configs/baseline.yaml --training.epochs 100 --data.batch_size 8

    # Resume from checkpoint
    python scripts/train.py --config configs/baseline.yaml --resume checkpoints/baseline_resnet18/last_checkpoint.pth

    # Full hybrid pipeline
    python scripts/train.py --config configs/hybrid.yaml
"""

import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Suppress TensorFlow logging before any imports that might trigger it
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch

from src.config import load_config, build_cli_parser
from src.utils.seed import set_seed
from src.utils.logger import ExperimentLogger
from src.datasets.unified import UnifiedDataModule
from src.models.factory import build_model
from src.training.trainer import Trainer
from src.training.losses import CombinedLoss
from src.training.schedulers import build_optimizer, build_scheduler
from src.evaluation.cross_domain import evaluate_cross_domain


def main():
    # -- Parse CLI and load config --
    parser = build_cli_parser()
    cli_args = sys.argv[1:]

    # Extract --config from args
    config_path = "configs/default.yaml"
    for i, arg in enumerate(cli_args):
        if arg == "--config" and i + 1 < len(cli_args):
            config_path = cli_args[i + 1]
            break

    cfg = load_config(config_path, cli_args=cli_args)

    # -- Set seed --
    set_seed(cfg.get("seed", 42))

    # -- Device --
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    if device.type == "cuda":
        print(f"     GPU: {torch.cuda.get_device_name(0)}")
        print(f"     VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # -- Logger --
    exp_name = cfg.experiment.get("name", "default")
    logger = ExperimentLogger(
        cfg.logging.get("log_dir", "logs"),
        exp_name,
        cfg,
    )

    # -- Data --
    logger.info("Loading datasets...")
    data_module = UnifiedDataModule(cfg)
    data_module.setup()

    train_loader = data_module.train_loader()
    val_loader = data_module.val_loader()

    # -- Model --
    logger.info("Building model...")
    cfg.model.num_classes = data_module.num_classes
    model = build_model(cfg)

    # -- Optimizer & Scheduler --
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    # -- Loss & Metrics --
    class_weights = data_module.get_class_weights().to(device)
    criterion = CombinedLoss(cfg, weights=class_weights)

    # -- Trainer --
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        config=cfg,
        logger=logger,
        device=device,
    )

    # -- Resume --
    resume_path = cfg.get("resume")
    if resume_path:
        trainer.resume(resume_path)

    # -- Train --
    logger.info("=" * 60)
    logger.info(f"  Experiment: {exp_name}")
    logger.info(f"  Config: {config_path}")
    logger.info(f"  Backbone: {cfg.model.get('backbone', 'resnet18')}")
    logger.info(f"  Segmentation: {cfg.model.get('use_segmentation', False)}")
    logger.info(f"  Severity: {cfg.model.get('use_severity', False)}")
    logger.info(f"  DANN: {cfg.model.get('use_dann', False)}")
    logger.info("=" * 60)

    result = trainer.fit(train_loader, val_loader)

    # -- Cross-domain evaluation --
    eval_datasets = cfg.evaluation.get("datasets", ["plantvillage"])
    if len(eval_datasets) > 1 or "plantdoc" in eval_datasets:
        logger.info("\nRunning cross-domain evaluation...")
        cross_results = evaluate_cross_domain(model, data_module, device, logger)

        # Log to TensorBoard
        for ds_name, metrics in cross_results.items():
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    logger.log_scalar(f"test/{ds_name}/{k}", v, 0)

    # -- Done --
    logger.info(f"\nTraining complete!")
    logger.info(f"   Best {trainer.monitor_metric}: {result['best_metric']:.4f}")
    logger.info(f"   Checkpoints: {trainer.ckpt_dir}")
    logger.info(f"   TensorBoard: tensorboard --logdir {cfg.logging.get('log_dir', 'logs')}")
    
    # Write IDE feedback summary
    os.makedirs("results", exist_ok=True)
    with open("results/last_run_summary.txt", "w") as f:
        f.write(f"Experiment: {exp_name}\n")
        f.write(f"Config: {config_path}\n")
        f.write(f"Best {trainer.monitor_metric}: {result['best_metric']:.4f}\n")
        f.write(f"Checkpoint: {os.path.join(trainer.ckpt_dir, 'best_checkpoint.pth')}\n")
        
    logger.close()


if __name__ == "__main__":
    main()
