"""
Quantitative evaluation of Head Consistency (Classification vs. Severity).
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from src.config import load_config
from src.models.factory import build_model
from src.utils.checkpoint import load_checkpoint
from src.datasets.plantvillage import PlantVillageDataset

def evaluate_consistency(model, dataloader, device):
    model.eval()
    
    # Healthy indices: 3, 4, 6, 10, 14, 17, 19, 22, 23, 24, 27, 37
    HEALTHY_INDICES = [3, 4, 6, 10, 14, 17, 19, 22, 23, 24, 27, 37]
    
    total_samples = 0
    consistency_scores = []
    contradictions = 0
    confidences = []
    severity_maes = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating Consistency"):
            images, labels, _, _, severity_targets = batch
            images = images.to(device)
            labels = labels.to(device)
            severity_targets = severity_targets.to(device)
            
            outputs = model(images)
            class_logits = outputs["class_logits"]
            severity_preds = outputs["severity"].squeeze()
            
            # 1. Classification
            probs = torch.softmax(class_logits, dim=1)
            conf, preds = torch.max(probs, dim=1)
            
            # 2. Severity (assume regression)
            sev_val = severity_preds
            
            # 3. Consistency Logic
            for i in range(len(labels)):
                is_healthy_pred = preds[i].item() in HEALTHY_INDICES
                s_pred = sev_val[i].item()
                s_target = severity_targets[i].item()
                
                # Consistency Metric
                if is_healthy_pred:
                    # We expect severity near 0
                    c_score = max(0, 1.0 - s_pred / 0.1)
                else:
                    # We expect severity > 0.05
                    c_score = min(1.0, s_pred / 0.05)
                
                consistency_scores.append(c_score)
                if c_score < 0.7:
                    contradictions += 1
                
                confidences.append(conf[i].item())
                severity_maes.append(abs(s_pred - s_target))
                total_samples += 1

    return {
        "avg_confidence": np.mean(confidences),
        "avg_severity_mae": np.mean(severity_maes),
        "avg_consistency": np.mean(consistency_scores),
        "contradiction_rate": (contradictions / total_samples) * 100,
        "total_samples": total_samples
    }

def main():
    parser = argparse.ArgumentParser(description="Evaluate Head Consistency")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="val")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset
    dataset = PlantVillageDataset(cfg.data.plantvillage_dir, split=args.split)
    dataloader = DataLoader(dataset, batch_size=cfg.data.batch_size, shuffle=False, num_workers=0)

    # Model
    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, device=str(device))
    model.to(device)

    results = evaluate_consistency(model, dataloader, device)
    
    print("\n" + "="*40)
    print(f"[RE-REPORT] Multi-task Consistency Report ({args.split})")
    print("="*40)
    print(f"Avg Classification Confidence: {results['avg_confidence']:.2%}")
    print(f"Avg Severity MAE           : {results['avg_severity_mae']:.4f}")
    print(f"Avg Consistency Score      : {results['avg_consistency']:.2%}")
    print(f"Contradiction Rate (FAIL)  : {results['contradiction_rate']:.2f}%")
    print(f"Total Samples Tested       : {results['total_samples']}")
    print("="*40)

if __name__ == "__main__":
    main()
