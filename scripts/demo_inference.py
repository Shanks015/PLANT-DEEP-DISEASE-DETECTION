"""
Single-image inference demo with visualization.

Usage:
    python scripts/demo_inference.py --config configs/baseline.yaml \
        --checkpoint checkpoints/baseline_resnet18/best_checkpoint.pth \
        --image path/to/leaf_image.jpg
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.config import load_config
from src.models.factory import build_model
from src.utils.checkpoint import load_checkpoint
from src.datasets.transforms import get_val_transforms, denormalize
from src.datasets.plantvillage import CLASS_NAMES
from src.evaluation.gradcam import GradCAM, find_target_layer
from src.models.severity import SEVERITY_CLASSES, severity_score_to_class


def main():
    parser = argparse.ArgumentParser(description="Single-image inference demo")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--no-gradcam", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    cfg = load_config(args.config)
    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, device=str(device))
    model.to(device)
    model.eval()

    # Load and transform image
    img = Image.open(args.image).convert("RGB")
    transform = get_val_transforms(cfg.data.get("image_size", 224))
    input_tensor = transform(img).unsqueeze(0).to(device)

    # Forward pass
    with torch.no_grad():
        outputs = model(input_tensor)

    logits = outputs["class_logits"] if isinstance(outputs, dict) else outputs
    probs = torch.softmax(logits, dim=1)
    top5_probs, top5_idx = probs.topk(5, dim=1)

    # Print results
    print(f"\n  🌿 Image: {args.image}")
    print(f"  {'='*50}")
    print(f"  Top-5 predictions:")
    for i in range(5):
        idx = top5_idx[0, i].item()
        prob = top5_probs[0, i].item()
        name = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"class_{idx}"
        marker = "  *" if i == 0 else "   "
        print(f"{marker} {prob:6.2%}  {name}")

    # Severity
    if "severity" in outputs:
        sev = outputs["severity"]
        if sev.shape[-1] == 1:
            score = sev.item()
            print(f"\n  Severity score: {score:.3f}")
            sev_class = SEVERITY_CLASSES[severity_score_to_class(torch.tensor([score])).item()]
            print(f"  Severity class: {sev_class}")
        else:
            sev_probs = torch.softmax(sev, dim=1)
            sev_idx = sev_probs.argmax(1).item()
            print(f"\n  Severity: {SEVERITY_CLASSES[sev_idx]} ({sev_probs[0, sev_idx]:.2%})")

    # Segmentation mask
    if "seg_logits" in outputs:
        seg_mask = outputs["seg_logits"].argmax(dim=1).squeeze().cpu().numpy()
        print(f"\n  Segmentation mask shape: {seg_mask.shape}")

    # Visualization
    num_cols = 2 if not args.no_gradcam else 1
    if "seg_logits" in outputs:
        num_cols += 1

    fig, axes = plt.subplots(1, num_cols, figsize=(6 * num_cols, 6))
    if num_cols == 1:
        axes = [axes]

    # Original image
    axes[0].imshow(img)
    pred_name = CLASS_NAMES[top5_idx[0, 0].item()]
    pred_prob = top5_probs[0, 0].item()
    axes[0].set_title(f"Prediction: {pred_name}\n({pred_prob:.1%})")
    axes[0].axis("off")

    col = 1
    # Grad-CAM
    if not args.no_gradcam:
        try:
            target_layer = find_target_layer(model)
            gradcam = GradCAM(model, target_layer)
            heatmap, overlay = gradcam(input_tensor, top5_idx[0, 0].item())
            axes[col].imshow(overlay)
            axes[col].set_title("Grad-CAM")
            axes[col].axis("off")
            col += 1
        except Exception as e:
            print(f"  [WARN] Grad-CAM failed: {e}")

    # Segmentation
    if "seg_logits" in outputs:
        cmap = plt.cm.get_cmap("viridis", 3)
        axes[col].imshow(seg_mask, cmap=cmap)
        axes[col].set_title("Segmentation\n(0=bg, 1=leaf, 2=lesion)")
        axes[col].axis("off")

    plt.tight_layout()

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"\n  Saved: {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
