"""
Generate publication-quality figures for Multi-task Goal C+.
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

def generate_figure(model, img_path, output_path, device):
    # Standard 224x224 transform
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    img = Image.open(img_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        
    class_logits = outputs["class_logits"]
    seg_logits = outputs["seg_logits"]
    severity = outputs["severity"]
    
    # Post-process
    pred_idx = class_logits.argmax(1).item()
    class_name = CLASS_NAMES[pred_idx]
    confidence = torch.softmax(class_logits, dim=1)[0][pred_idx].item()
    
    seg_mask = torch.softmax(seg_logits, dim=1)[0].cpu().numpy()
    mask_idx = seg_mask.argmax(0)
    
    vis_mask = np.zeros((224, 224, 3), dtype=np.uint8)
    vis_mask[mask_idx == 1] = [0, 200, 0] # Green leaf
    vis_mask[mask_idx == 2] = [200, 0, 0] # Red lesion
    
    sev_val = severity.item() * 100
    
    # Plotting
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # 1. Input Image
    axes[0].imshow(img.resize((224, 224)))
    axes[0].set_title("(a) Input Image")
    axes[0].axis("off")
    
    # 2. Predicted Mask
    axes[1].imshow(vis_mask)
    axes[1].set_title("(b) Multi-task Mask")
    axes[1].axis("off")
    
    # 3. Final Overlay
    img_np = np.array(img.resize((224, 224)))
    overlay = (img_np * 0.7 + vis_mask * 0.3).astype(np.uint8)
    axes[2].imshow(overlay)
    axes[2].set_title(f"(c) Overlay (Sev={sev_val:.1f}%)")
    axes[2].axis("off")
    
    # 4. Consistency Dashboard
    # Just text for now
    axes[3].set_facecolor('#f0f0f0')
    axes[3].text(0.5, 0.7, f"CLASS: {class_name}", ha='center', fontweight='bold', fontsize=10)
    axes[3].text(0.5, 0.5, f"CONF: {confidence:.1%}", ha='center', fontsize=12)
    
    # Check consistency
    HEALTHY_INDICES = [3, 4, 6, 10, 14, 17, 19, 22, 23, 24, 27, 37]
    is_healthy = pred_idx in HEALTHY_INDICES
    if (is_healthy and sev_val > 5.0) or (not is_healthy and sev_val < 2.0):
        c_status = "[WARN] CONTRADICTION"
        c_color = "red"
    else:
        c_status = "[OK] CONSISTENT"
        c_color = "green"
        
    axes[3].text(0.5, 0.3, f"{c_status}", ha='center', fontweight='bold', fontsize=14, color=c_color)
    axes[3].set_title("(d) Consistency Check")
    axes[3].set_xticks([])
    axes[3].set_yticks([])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, device=str(device))
    model.to(device)
    model.eval()
    
    # Test on a few samples from the validation set
    val_dir = os.path.join(cfg.data.plantvillage_dir, "val")
    # Finding some real samples
    samples = [
        (os.path.join(val_dir, "Pepper__bell___Bacterial_spot", "01613cd0-d3cd-4e96-945c-a312002037bf___JR_B.Spot 3262.JPG"), "results/paper_diseased.png"),
        (os.path.join(val_dir, "Pepper__bell___healthy", "ff55573a-3ae9-4c76-957b-6b3e2665f4a3___JR_HL 8701.JPG"), "results/paper_healthy.png"),
    ]
    
    for img_path, out_path in samples:
        try:
            generate_figure(model, img_path, out_path, device)
            print(f"[OK] Generated {out_path}")
        except Exception as e:
            print(f"[FAIL] {img_path}: {e}")

if __name__ == "__main__":
    main()
