"""
Evaluation entry point.

Usage:
    # Evaluate on PlantDoc
    python scripts/evaluate.py --config configs/baseline.yaml \
        --checkpoint checkpoints/baseline_resnet18/best_checkpoint.pth \
        --dataset plantdoc

    # Profile model for edge deployment
    python scripts/evaluate.py --config configs/hybrid.yaml --profile-only

    # Full evaluation with Grad-CAM
    python scripts/evaluate.py --config configs/baseline.yaml \
        --checkpoint checkpoints/baseline_resnet18/best_checkpoint.pth \
        --gradcam
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import matplotlib.pyplot as plt
import numpy as np

from src.config import load_config
from src.utils.seed import set_seed
from src.datasets.unified import UnifiedDataModule
from src.models.factory import build_model
from src.evaluation.metrics import compute_classification_metrics, compute_confusion_matrix
from src.evaluation.cross_domain import evaluate_cross_domain
from src.evaluation.profiler import profile_model
from src.evaluation.gradcam import GradCAM, find_target_layer, batch_gradcam
from src.datasets.plantvillage import CLASS_NAMES
from src.utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="all",
                        help="Dataset to evaluate: plantvillage, plantdoc, field, all")
    parser.add_argument("--profile-only", action="store_true",
                        help="Only profile model (no data needed)")
    parser.add_argument("--gradcam", action="store_true",
                        help="Generate Grad-CAM visualizations")
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup data
    data_module = UnifiedDataModule(cfg)
    data_module.setup()
    
    # Build model (with dynamic class count)
    cfg.model.num_classes = data_module.num_classes
    model = build_model(cfg)

    # Profile only mode
    if args.profile_only:
        profile_model(model, device=str(device))
        return

    # Load checkpoint
    print(f"DEBUG: args.checkpoint = {args.checkpoint}")
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, device=str(device))
    else:
        print("[WARN] No checkpoint specified, using random weights!")

    model.to(device)
    model.eval()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Evaluate
    final_summary_lines = []
    if args.dataset == "all":
        results = evaluate_cross_domain(model, data_module, device)
        for ds, m in results.items():
            final_summary_lines.append(f"  {ds.capitalize()}: Acc={m['accuracy']:.4f}, F1={m['f1']:.4f}")
    else:
        loader = data_module.test_loader(args.dataset)
        all_preds, all_labels = [], []
        for batch in loader:
            images, labels = batch[:2]
            images = images.to(device)
            with torch.no_grad():
                outputs = model(images)
                logits = outputs["class_logits"] if isinstance(outputs, dict) else outputs
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())

        metrics = compute_classification_metrics(all_labels, all_preds)
        print(f"\n  [{args.dataset}] acc={metrics['accuracy']:.4f}  "
              f"f1={metrics['f1']:.4f}  bal_acc={metrics['balanced_accuracy']:.4f}")
        print(f"DEBUG: First 10 labels: {all_labels[:10]}")
        print(f"DEBUG: First 10 preds:  {all_preds[:10]}")
        
        # If multi-task, compute additional metrics
        if "seg_logits" in outputs and "severity" in outputs:
            # Note: This is a simplified per-batch calculation for the sample run
            # For a full dataset, we'd need a separate metric accumulator
            print(f"  [Multi-task] Segmentation and Severity metrics are logged during training.")
            
        final_summary_lines.append(f"  {args.dataset.capitalize()}: Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}")

        # Confusion matrix
        cm = compute_confusion_matrix(all_labels, all_preds)
        _save_confusion_matrix(cm, args.output_dir, args.dataset)

    # Profile
    profile_model(model, device=str(device))

    # Grad-CAM
    if args.gradcam:
        print("\nGenerating Grad-CAM visualizations...")
        if not args.checkpoint:
            print("  [WARN] No checkpoint provided, generating Grad-CAM with random weights.")
        _generate_gradcam(model, data_module, device, args.output_dir, cfg)

    print(f"\n[OK] Results saved to {args.output_dir}")
    print("\n" + "=" * 60)
    print("  FINAL EVALUATION SUMMARY")
    for line in final_summary_lines:
        print(line)
    if args.checkpoint:
        print(f"  Checkpoint used: {args.checkpoint}")
    print("=" * 60 + "\n")


def _save_confusion_matrix(cm, output_dir, dataset_name):
    """Save confusion matrix as an image."""
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=False, cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix - {dataset_name}")
    path = os.path.join(output_dir, f"confusion_matrix_{dataset_name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved confusion matrix: {path}")


def _generate_gradcam(model, data_module, device, output_dir, cfg):
    """Generate and save Grad-CAM visualizations for PlantDoc failures."""
    target_layer = find_target_layer(model)
    loader = data_module.test_loader("plantdoc") # Target the failing domain

    gradcam_dir = os.path.join(output_dir, "gradcam_failures")
    os.makedirs(gradcam_dir, exist_ok=True)

    count = 0
    max_viz = 12
    
    print(f"Searching for {max_viz} misclassified samples in PlantDoc...")
    
    for batch in loader:
        if count >= max_viz:
            break
            
        images, labels = batch[:2]
        images_gpu = images.to(device)
        
        with torch.no_grad():
            outputs = model(images_gpu)
            logits = outputs["class_logits"] if isinstance(outputs, dict) else outputs
            preds = logits.argmax(1)
        
        # Find misclassified indices in this batch
        mask = preds.cpu() != labels
        failed_indices = torch.where(mask)[0]
        
        if len(failed_indices) == 0:
            continue
            
        # Process failed samples
        for idx in failed_indices:
            if count >= max_viz:
                break
                
            img = images_gpu[idx:idx+1]
            true_label = labels[idx].item()
            pred_label = preds[idx].item()
            
            # Generate Grad-CAM
            heatmap, overlay = batch_gradcam(model, img, target_layer)[0]
            
            true_name = CLASS_NAMES[true_label] if true_label < len(CLASS_NAMES) else f"class_{true_label}"
            pred_name = CLASS_NAMES[pred_label] if pred_label < len(CLASS_NAMES) else f"class_{pred_label}"
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes[0].imshow(overlay)
            axes[0].set_title(f"True: {true_name}\nPred: {pred_name}", color="red", fontsize=10)
            axes[0].axis("off")
            
            axes[1].imshow(heatmap, cmap="jet")
            axes[1].set_title("Grad-CAM Heatmap", fontsize=10)
            axes[1].axis("off")
            
            safe_true_name = true_name.replace("/", "_").replace(" ", "_")
            path = os.path.join(gradcam_dir, f"fail_{count}_{safe_true_name}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            
            count += 1

    print(f"  Saved {count} failure visualizations to {gradcam_dir}")


if __name__ == "__main__":
    main()
