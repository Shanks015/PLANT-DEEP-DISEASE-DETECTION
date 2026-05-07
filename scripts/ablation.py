"""
Ablation study runner.

Runs multiple experiments from a list of configs and collects
results into a comparison table.

Usage:
    python scripts/ablation.py
    python scripts/ablation.py --epochs 10  # quick test
"""

import argparse
import os
import sys
import json
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch

from src.config import load_config
from src.utils.seed import set_seed
from src.datasets.unified import UnifiedDataModule
from src.models.factory import build_model
from src.training.trainer import Trainer
from src.training.losses import CombinedLoss
from src.training.schedulers import build_optimizer, build_scheduler
from src.evaluation.cross_domain import evaluate_cross_domain


# Default ablation configurations to compare
ABLATION_CONFIGS = [
    "configs/baseline.yaml",
    "configs/segmentation.yaml",
    "configs/domain_adaptation.yaml",
    "configs/hybrid.yaml",
]


def run_ablation(configs: list[str], epoch_override: int | None = None):
    """Run all ablation experiments and collect results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = {}

    for config_path in configs:
        if not os.path.exists(config_path):
            print(f"  [WARN] Config not found: {config_path}, skipping")
            continue

        cfg = load_config(config_path)
        exp_name = cfg.experiment.get("name", os.path.basename(config_path))

        if epoch_override:
            cfg.training["epochs"] = epoch_override

        print(f"\n{'='*60}")
        print(f"  ABLATION: {exp_name}")
        print(f"  Config: {config_path}")
        print(f"  Epochs: {cfg.training.get('epochs', 50)}")
        print(f"{'='*60}\n")

        set_seed(cfg.get("seed", 42))

        try:
            # Setup
            data_module = UnifiedDataModule(cfg)
            data_module.setup()

            model = build_model(cfg)
            optimizer = build_optimizer(model, cfg)
            scheduler = build_scheduler(optimizer, cfg)

            severity_mode = cfg.model.get("severity", {}).get("mode", "classification")
            criterion = CombinedLoss(
                weights=dict(cfg.training.get("loss_weights", {})),
                severity_mode=severity_mode,
            )

            from src.utils.logger import ExperimentLogger
            logger = ExperimentLogger(
                cfg.logging.get("log_dir", "logs"),
                f"ablation_{exp_name}",
                cfg,
            )

            trainer = Trainer(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                criterion=criterion,
                config=cfg,
                logger=logger,
                device=device,
            )

            # Train
            result = trainer.fit(
                data_module.train_loader(),
                data_module.val_loader(),
            )

            # Cross-domain eval
            cross_results = evaluate_cross_domain(model, data_module, device, logger)

            # Collect results
            all_results[exp_name] = {
                "config": config_path,
                "best_metric": result["best_metric"],
                "cross_domain": {
                    ds: {k: v for k, v in m.items() if isinstance(v, (int, float))}
                    for ds, m in cross_results.items()
                },
            }

            logger.close()

        except Exception as e:
            print(f"  ❌ Error in {exp_name}: {e}")
            import traceback
            traceback.print_exc()
            all_results[exp_name] = {"error": str(e)}

    # Print and save summary
    _print_ablation_table(all_results)
    _save_results(all_results)


def _print_ablation_table(results: dict):
    """Print formatted ablation results table."""
    print("\n" + "=" * 80)
    print("  ABLATION STUDY RESULTS")
    print("=" * 80)
    print(f"  {'Experiment':<25} {'Best Val Metric':>15} {'PV Acc':>10} {'PD Acc':>10} {'PD F1':>8}")
    print("-" * 80)

    for name, res in results.items():
        if "error" in res:
            print(f"  {name:<25} {'ERROR':>15}")
            continue

        best = res.get("best_metric", 0)
        cd = res.get("cross_domain", {})
        pv_acc = cd.get("plantvillage", {}).get("accuracy", 0)
        pd_acc = cd.get("plantdoc", {}).get("accuracy", 0)
        pd_f1 = cd.get("plantdoc", {}).get("f1", 0)

        print(f"  {name:<25} {best:>15.4f} {pv_acc:>10.4f} {pd_acc:>10.4f} {pd_f1:>8.4f}")

    print("=" * 80)


def _save_results(results: dict):
    """Save results to JSON."""
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"results/ablation_{timestamp}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  [DATA] Results saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument(
        "--configs", nargs="+", default=None,
        help="List of config files to compare"
    )
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs for quick testing")
    args = parser.parse_args()

    configs = args.configs or ABLATION_CONFIGS
    run_ablation(configs, args.epochs)


if __name__ == "__main__":
    main()
