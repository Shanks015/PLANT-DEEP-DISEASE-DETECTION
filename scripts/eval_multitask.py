"""
Quantitative evaluation for multi-task model (mIoU and Severity metrics).
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
from tqdm import tqdm

from src.config import load_config
from src.datasets.unified import UnifiedDataModule
from src.models.factory import build_model
from src.utils.checkpoint import load_checkpoint

def compute_iou(pred, target, num_classes=3):
    ious = []
    pred = pred.view(-1)
    target = target.view(-1)
    for cls in range(num_classes):
        pred_inds = (pred == cls)
        target_inds = (target == cls)
        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()
        if union == 0:
            ious.append(float('nan')) # If no ground truth, ignore
        else:
            ious.append(intersection / max(union, 1))
    return ious

def main():
    parser = argparse.ArgumentParser(description="Multi-task Quantitative Evaluation")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup data
    data_module = UnifiedDataModule(cfg)
    data_module.setup()
    loader = data_module.test_loader("plantvillage")

    # Build and load model
    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, device=str(device))
    model.to(device)
    model.eval()

    total_ious = []
    sev_errors = []
    sev_correct = 0
    total_samples = 0

    print(f"Evaluating multi-task metrics on {len(loader.dataset)} samples...")
    for batch in tqdm(loader):
        images, labels, domains, masks, severities = batch
        images = images.to(device)
        masks = masks.to(device)
        severities = severities.to(device)

        with torch.no_grad():
            outputs = model(images)
            seg_logits = outputs["seg_logits"]
            sev_out = outputs["severity"]

        # Segmentation mIoU
        pred_masks = seg_logits.argmax(1)
        batch_ious = compute_iou(pred_masks, masks)
        total_ious.append(batch_ious)

        # Severity metrics
        if sev_out.shape[1] == 3: # Classification mode
            pred_sev = sev_out.argmax(1)
            sev_correct += (pred_sev == severities).sum().item()
        else: # Regression mode
            pred_sev = sev_out.view(-1)
            sev_errors.extend(torch.abs(pred_sev - severities).cpu().numpy())
        
        total_samples += labels.size(0)

    # Aggregate metrics
    mean_ious = np.nanmean(total_ious, axis=0)
    mIoU = np.nanmean(mean_ious)

    print("\n" + "="*40)
    print("  MULTI-TASK QUANTITATIVE RESULTS")
    print("="*40)
    print(f"  Segmentation mIoU:     {mIoU:.4f}")
    print(f"    - Background IoU:    {mean_ious[0]:.4f}")
    print(f"    - Leaf IoU:          {mean_ious[1]:.4f}")
    print(f"    - Lesion IoU:        {mean_ious[2]:.4f}")
    print("-" * 40)
    
    if len(sev_errors) > 0:
        mae = np.mean(sev_errors)
        print(f"  Severity MAE:          {mae:.4f}")
    else:
        sev_acc = sev_correct / total_samples
        print(f"  Severity Accuracy:     {sev_acc:.4%}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()
