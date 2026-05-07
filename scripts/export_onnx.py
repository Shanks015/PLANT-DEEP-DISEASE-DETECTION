"""
ONNX model export script.

Usage:
    python scripts/export_onnx.py --config configs/hybrid.yaml \
        --checkpoint checkpoints/hybrid_full/best_checkpoint.pth \
        --output exports/model.onnx
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np

from src.config import load_config
from src.models.factory import build_model
from src.utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="exports/model.onnx")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = "cpu"  # export on CPU for compatibility

    # Build and load model
    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, device=device)
    model.eval()

    # Create dummy input
    dummy = torch.randn(1, 3, args.image_size, args.image_size)

    # Export
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Wrap model to output all heads + backbone features for debugging
    class OnnxWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, x):
            out = self.model(x)
            # Return class_logits, seg_logits, severity, and pooled features
            return out["class_logits"], out["seg_logits"], out["severity"], out["features"]

    wrapper = OnnxWrapper(model)

    torch.onnx.export(
        wrapper,
        dummy,
        args.output,
        opset_version=args.opset,
        input_names=["input"],
        output_names=["class_logits", "seg_logits", "severity", "features"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "class_logits": {0: "batch_size"},
            "seg_logits": {0: "batch_size"},
            "severity": {0: "batch_size"},
            "features": {0: "batch_size"},
        },
    )
    print(f"\n[OK] ONNX model saved to {args.output}")

    # Create static stable input for validation
    static_dummy = torch.randn(1, 3, args.image_size, args.image_size) * 0.5
    dummy_np = static_dummy.numpy()

    # Validate
    try:
        import onnx
        import onnxruntime as ort

        onnx_model = onnx.load(args.output)
        onnx.checker.check_model(onnx_model)
        print("   ONNX model validation: [OK] PASSED")

        # Compare outputs
        session = ort.InferenceSession(args.output)
        onnx_outs = session.run(None, {"input": dummy_np})

        with torch.no_grad():
            torch_outs = wrapper(static_dummy)

        for i, name in enumerate(["class_logits", "seg_logits", "severity", "features"]):
            t_out = torch_outs[i].numpy()
            o_out = onnx_outs[i]
            diff = np.abs(t_out - o_out).max()
            print(f"   Max {name} difference: {diff:.6f}")
            if diff < 1e-3:
                print(f"   {name} match: [OK] PASSED")
            else:
                print(f"   {name} match: [WARN] SIGNIFICANT DIFFERENCE")
                print(f"     Torch range: {t_out.min():.4f} to {t_out.max():.4f}")
                print(f"     ONNX range:  {o_out.min():.4f} to {o_out.max():.4f}")

    except ImportError:
        print("   Install onnx + onnxruntime for validation")


if __name__ == "__main__":
    main()
