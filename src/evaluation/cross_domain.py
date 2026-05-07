"""
Cross-domain evaluation pipeline.

Evaluates a model trained on one domain (e.g., PlantVillage)
across other domains (PlantDoc, field) to measure domain transfer.
"""

import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import compute_classification_metrics, compute_confusion_matrix
from ..datasets.plantvillage import CLASS_NAMES


@torch.no_grad()
def evaluate_cross_domain(
    model: nn.Module,
    data_module,
    device: torch.device,
    logger=None,
) -> dict[str, dict]:
    """
    Evaluate model across all available test domains.

    Args:
        model: trained model
        data_module: UnifiedDataModule with test loaders
        device: torch device
        logger: optional ExperimentLogger

    Returns:
        dict mapping dataset_name -> metrics dict
    """
    model.eval()
    results = {}

    for ds_name in data_module.test_dataset_names():
        loader = data_module.test_loader(ds_name)
        metrics = _evaluate_on_loader(model, loader, device, ds_name)
        results[ds_name] = metrics

        # Log
        msg = (
            f"  [{ds_name}] "
            f"acc={metrics['accuracy']:.4f}  "
            f"f1={metrics['f1']:.4f}  "
            f"bal_acc={metrics['balanced_accuracy']:.4f}"
        )
        if logger:
            logger.info(msg)
        else:
            print(msg)

    # Print comparison table
    _print_comparison_table(results)

    return results


@torch.no_grad()
def _evaluate_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    name: str,
) -> dict:
    """Evaluate model on a single DataLoader."""
    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc=f"Evaluating {name}", leave=False):
        images, labels = batch[:2]
        images = images.to(device, non_blocking=True)

        outputs = model(images)
        if isinstance(outputs, dict):
            logits = outputs["class_logits"]
        else:
            logits = outputs

        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    metrics = compute_classification_metrics(all_labels, all_preds)
    metrics["num_samples"] = len(all_labels)
    metrics["confusion_matrix"] = compute_confusion_matrix(all_labels, all_preds)

    return metrics


def _print_comparison_table(results: dict) -> None:
    """Print a formatted comparison table of cross-domain results."""
    print("\n" + "=" * 65)
    print("  CROSS-DOMAIN EVALUATION RESULTS")
    print("=" * 65)
    print(f"  {'Dataset':<15} {'Samples':>8} {'Accuracy':>10} {'F1':>8} {'Bal.Acc':>10}")
    print("-" * 65)
    for name, m in results.items():
        print(
            f"  {name:<15} {m.get('num_samples', 0):>8} "
            f"{m['accuracy']:>10.4f} {m['f1']:>8.4f} {m['balanced_accuracy']:>10.4f}"
        )
    print("=" * 65 + "\n")
