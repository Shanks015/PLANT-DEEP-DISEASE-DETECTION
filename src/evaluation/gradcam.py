"""
Grad-CAM visualization for model interpretability.

Generates heatmap overlays showing which image regions the model
focuses on for its predictions.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..datasets.transforms import denormalize


class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping.

    Usage:
        gradcam = GradCAM(model, target_layer)
        heatmap, overlay = gradcam(image_tensor, class_idx=None)

    Args:
        model: the neural network
        target_layer: nn.Module to extract activations from
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: (1, 3, H, W) input image
            class_idx: target class (None = predicted class)

        Returns:
            heatmap: (H, W) normalized heatmap
            overlay: (H, W, 3) uint8 overlay image
        """
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)

        # Forward
        outputs = self.model(input_tensor)
        if isinstance(outputs, dict):
            logits = outputs["class_logits"]
        else:
            logits = outputs

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # Backward for target class
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward(retain_graph=True)

        # Compute Grad-CAM
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Hooks did not capture gradients/activations")

        # Global average pool the gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)  # only positive contributions

        # Normalize
        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to input size
        input_h, input_w = input_tensor.shape[2:]
        heatmap = cv2.resize(cam, (input_w, input_h))

        # Create overlay
        orig = denormalize(input_tensor.squeeze().detach().cpu())
        orig = orig.permute(1, 2, 0).numpy()
        orig = np.clip(orig * 255, 0, 255).astype(np.uint8)

        heatmap_colored = cv2.applyColorMap(
            (heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(orig, 0.6, heatmap_colored, 0.4, 0)

        return heatmap, overlay


def find_target_layer(model: torch.nn.Module) -> torch.nn.Module:
    """
    Auto-detect the best target layer for Grad-CAM.

    Heuristic: find the last Conv2d layer or last transformer block.
    """
    target = None
    for name, module in model.named_modules():
        # Skip decoder and segmentation-only heads to focus on feature extractor
        if "decoder" in name.lower() or "seg_head" in name.lower():
            continue

        if isinstance(module, torch.nn.Conv2d):
            target = module
        # Also check for transformer blocks
        if "transformer" in name.lower() and hasattr(module, "ffn"):
            target = module

    if target is None:
        raise ValueError("Could not auto-detect target layer for Grad-CAM")

    return target


def batch_gradcam(
    model: torch.nn.Module,
    images: torch.Tensor,
    target_layer: torch.nn.Module | None = None,
    class_indices: list[int] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Generate Grad-CAM for a batch of images.

    Returns:
        list of (heatmap, overlay) tuples
    """
    if target_layer is None:
        target_layer = find_target_layer(model)

    gradcam = GradCAM(model, target_layer)
    results = []

    for i in range(images.shape[0]):
        img = images[i:i+1]
        cls_idx = class_indices[i] if class_indices else None
        heatmap, overlay = gradcam(img, cls_idx)
        results.append((heatmap, overlay))

    return results
