"""
Inference demo for multi-task model (Classification + Segmentation + Severity).
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torchvision.transforms as T

from src.config import load_config
from src.models.factory import build_model
from src.utils.checkpoint import load_checkpoint
from src.datasets.plantvillage import CLASS_NAMES

def main():
    parser = argparse.ArgumentParser(description="Multi-task Inference Demo")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--output", type=str, default="demo_results.png")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build and load model
    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, device=str(device))
    model.to(device)
    model.eval()

    # Preprocess
    img = Image.open(args.image).convert("RGB")
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = transform(img).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        
    class_logits = outputs["class_logits"]
    seg_logits = outputs["seg_logits"]
    severity = outputs["severity"]

    # Post-process
    # Classification
    pred_idx = class_logits.argmax(1).item()
    class_name = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else f"Class {pred_idx}"
    confidence = torch.softmax(class_logits, dim=1)[0][pred_idx].item()

    # Segmentation
    seg_mask = torch.softmax(seg_logits, dim=1)[0].cpu().numpy()
    # 0: Background, 1: Leaf, 2: Lesion
    # Create an RGB visualization: Background=Black, Leaf=Green, Lesion=Red
    h, w = seg_mask.shape[1], seg_mask.shape[2]
    vis_mask = np.zeros((h, w, 3), dtype=np.uint8)
    mask_idx = seg_mask.argmax(0)
    vis_mask[mask_idx == 1] = [0, 255, 0] # Green leaf
    vis_mask[mask_idx == 2] = [255, 0, 0] # Red lesion

    # Severity post-process
    sev_val = severity.item() if severity.dim() == 2 else 0.0 # assume regression for now
    if severity.shape[1] == 3: # Classification: [Low, Medium, High]
        sev_idx = severity.argmax(1).item()
        sev_labels = ["Low", "Medium", "High"]
        sev_text = f"Severity: {sev_labels[sev_idx]}"
        sev_score = sev_idx / 2.0
    else: # Regression
        sev_text = f"Severity: {sev_val*100:.1f}%"
        sev_score = sev_val

    # Consistency Score
    # Healthy indices: 3, 4, 6, 10, 14, 17, 19, 22, 23, 24, 27, 37
    HEALTHY_INDICES = [3, 4, 6, 10, 14, 17, 19, 22, 23, 24, 27, 37]
    is_healthy_cls = pred_idx in HEALTHY_INDICES
    
    # Consistency Logic: 
    # If Cls says Healthy: Consistency = 1.0 - Severity (we want 0 severity)
    # If Cls says Diseased: Consistency = 1.0 if Severity > 0.05, else lower
    if is_healthy_cls:
        consistency_score = max(0, 1.0 - sev_score / 0.1) # strictly healthy < 10%
    else:
        consistency_score = min(1.0, sev_score / 0.05) # strictly diseased > 5%
    
    cons_status = "[OK] MATCH" if consistency_score > 0.7 else "[WARN] CONTRADICTION"

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    
    # Original image (resized)
    axes[0].imshow(img.resize((224, 224)))
    axes[0].set_title(f"Classification\n{class_name}\n({confidence:.1%})")
    axes[0].axis("off")

    # Segmentation mask
    axes[1].imshow(vis_mask)
    axes[1].set_title("Predicted Mask\n(Green=Leaf, Red=Lesion)")
    axes[1].axis("off")

    # Overlay
    img_np = np.array(img.resize((224, 224)))
    overlay = (img_np * 0.7 + vis_mask * 0.3).astype(np.uint8)
    axes[2].imshow(overlay)
    axes[2].set_title(f"Multi-task Overlay\n{sev_text}\nCons: {consistency_score:.1%} {cons_status}")
    axes[2].axis("off")

    plt.tight_layout()
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"[OK] Demo result saved to {args.output}")
    print(f"   Class: {class_name} ({confidence:.1%})")
    print(f"   {sev_text}")
    print(f"   Consistency: {consistency_score:.1%} {cons_status}")

if __name__ == "__main__":
    main()
