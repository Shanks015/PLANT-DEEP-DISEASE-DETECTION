"""
Combined loss functions for multi-task training.

Handles classification, segmentation, severity estimation,
and domain adaptation losses with configurable weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.segmentation import DiceLoss


class CombinedLoss(nn.Module):
    """
    Weighted combination of multiple loss components.

    Active losses are determined by the model outputs at runtime:
        - class_logits -> classification loss
        - seg_logits -> segmentation loss (Dice + CE)
        - severity -> severity loss (MSE or CE)
        - domain_logits -> domain adversarial loss

    Args:
        weights: dict with loss component weights
        label_smoothing: label smoothing for classification CE
        severity_mode: 'regression' or 'classification'
    """

    def __init__(self, cfg, weights: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg
        self.label_smoothing = cfg.training.get("label_smoothing", 0.1)
        self.cls_loss = nn.CrossEntropyLoss(
            label_smoothing=self.label_smoothing,
            weight=weights,
        )
        self.dice_loss = DiceLoss()
        self.seg_ce_loss = nn.CrossEntropyLoss()
        self.domain_loss = nn.BCEWithLogitsLoss()

        self.weights = cfg.training.get("loss_weights", {}) or {
            "classification": 1.0,
            "segmentation": 0.5,
            "severity": 0.3,
            "domain": 0.3,
        }

        self.severity_mode = cfg.get("severity_mode", "classification")
        if self.severity_mode == "regression":
            self.severity_loss = nn.MSELoss()
        else:
            self.severity_loss = nn.CrossEntropyLoss()

        # Healthy class indices (38 classes)
        self.healthy_mask = [3, 4, 6, 10, 14, 17, 19, 22, 23, 24, 27, 37]

        # Disease-to-Species Mapping (38 diseases -> 14 species)
        self.register_buffer("class_to_species", torch.tensor([
            0, 0, 0, 0, # Apple
            1,          # Blueberry
            2, 2,       # Cherry
            3, 3, 3, 3, # Corn
            4, 4, 4, 4, # Grape
            5,          # Orange
            6, 6,       # Peach
            7, 7,       # Pepper
            8, 8, 8,    # Potato
            9,          # Raspberry
            10,         # Soybean
            11,         # Squash
            12, 12,     # Strawberry
            13, 13, 13, 13, 13, 13, 13, 13, 13, 13 # Tomato
        ]))
        
        self.species_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute combined loss.
        """
        device = next(iter(outputs.values())).device
        total_loss = torch.tensor(0.0, device=device)
        components = {}

        # 1. Classification loss
        if "class_logits" in outputs and "class_labels" in targets:
            w = self.weights.get("classification", 1.0)
            if w > 0:
                cls_l = self.cls_loss(outputs["class_logits"], targets["class_labels"])
                total_loss = total_loss + w * cls_l
                components["cls_loss"] = cls_l.item()

        # 1b. Species loss (derived from class_labels)
        if "species_logits" in outputs and "class_labels" in targets:
            w = self.weights.get("species", 0.5)
            if w > 0:
                species_targets = self.class_to_species[targets["class_labels"]]
                species_l = self.species_loss(outputs["species_logits"], species_targets)
                total_loss = total_loss + w * species_l
                components["species_loss"] = species_l.item()

        # 2. Segmentation loss (Dice + CE)
        if "seg_logits" in outputs and "seg_masks" in targets:
            w = self.weights.get("segmentation", 0.5)
            if w > 0:
                masks = targets["seg_masks"]
                # Use mean of mask to check if it's a dummy (-1)
                # PlantVillage uses 0, 1, 2. Dummy uses -1.
                valid_mask = (masks.view(masks.size(0), -1).float().mean(dim=1) >= 0)
                if valid_mask.any():
                    dice = self.dice_loss(outputs["seg_logits"][valid_mask], masks[valid_mask])
                    seg_ce = self.seg_ce_loss(outputs["seg_logits"][valid_mask], masks[valid_mask].long())
                    seg_l = 0.5 * dice + 0.5 * seg_ce
                    total_loss = total_loss + w * seg_l
                    components["seg_loss"] = seg_l.item()
                    components["dice_loss"] = dice.item()

        # 3. Severity loss
        if "severity" in outputs and "severity_labels" in targets:
            w = self.weights.get("severity", 0.3)
            if w > 0:
                sev_pred = outputs["severity"]
                sev_target = targets["severity_labels"]
                valid_mask = (sev_target >= 0)
                if valid_mask.any():
                    if self.severity_mode == "regression":
                        sev_l = self.severity_loss(sev_pred[valid_mask].squeeze(), sev_target[valid_mask].float())
                    else:
                        sev_l = self.severity_loss(sev_pred[valid_mask], sev_target[valid_mask].long())
                    total_loss = total_loss + w * sev_l
                    components["sev_loss"] = sev_l.item()

        # 4. Consistency loss (Refinement)
        # Penalize if 'healthy' label but high predicted severity, OR 'diseased' label but 0 severity
        if "severity" in outputs and "class_labels" in targets:
            w = self.weights.get("consistency", 0.2)
            if w > 0:
                # Only for samples with valid severity targets (or all? usually consistency is internal)
                # But if we have -1 targets for field, we should probably only do consistency where we are sure?
                # Actually consistency uses class_labels which we ALWAYS have. 
                # But it uses predicted severity.
                sev_pred = outputs["severity"].squeeze()
                if sev_pred.dim() > 1: # if classification, take softmax and expected value
                    sev_probs = F.softmax(sev_pred, dim=1)
                    # expected class index
                    sev_pred_val = torch.sum(sev_probs * torch.tensor([0.0, 1.0, 2.0], device=device), dim=1) / 2.0
                else:
                    sev_pred_val = sev_pred

                labels = targets["class_labels"]
                
                # Create boolean mask for healthy samples
                is_healthy_target = torch.zeros_like(labels, dtype=torch.bool)
                for h_idx in self.healthy_mask:
                    is_healthy_target |= (labels == h_idx)
                
                # Loss term A: Healthy target should have near-zero severity
                cons_l_healthy = sev_pred_val[is_healthy_target].mean() if is_healthy_target.any() else 0.0
                
                # Loss term B: Diseased target should have severity > 0.05
                diseased_mask = ~is_healthy_target
                cons_l_diseased = F.relu(0.05 - sev_pred_val[diseased_mask]).mean() if diseased_mask.any() else 0.0
                
                cons_l = (cons_l_healthy + cons_l_diseased)
                total_loss = total_loss + w * cons_l
                components["cons_loss"] = cons_l.item() if isinstance(cons_l, torch.Tensor) else cons_l

        # 5. Domain adversarial loss
        if "domain_logits" in outputs and "domain_labels" in targets:
            w = self.weights.get("domain", 0.3)
            if w > 0:
                dom_l = self.domain_loss(
                    outputs["domain_logits"].squeeze(),
                    targets["domain_labels"].float(),
                )
                total_loss = total_loss + w * dom_l
                components["dom_loss"] = dom_l.item()

        components["total_loss"] = total_loss.item()
        return total_loss, components
