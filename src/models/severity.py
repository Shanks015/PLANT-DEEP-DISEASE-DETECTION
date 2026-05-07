"""
Severity estimation head.

Supports:
    - Regression mode: outputs a continuous severity score in [0, 1]
    - Classification mode: outputs logits for 3 classes (low, medium, high)
"""

import torch
import torch.nn as nn


SEVERITY_CLASSES = ["low", "medium", "high"]


class SeverityHead(nn.Module):
    """
    Severity estimation head.

    Args:
        in_features: input feature dimension
        mode: 'regression' or 'classification'
        num_classes: number of severity classes (only for classification mode)
    """

    def __init__(
        self,
        in_features: int,
        mode: str = "classification",
        num_classes: int = 3,
    ):
        super().__init__()
        self.mode = mode

        if mode == "regression":
            self.head = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
                nn.Sigmoid(),  # output in [0, 1]
            )
        elif mode == "classification":
            self.head = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes),
            )
        else:
            raise ValueError(f"Unknown severity mode: {mode}")

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, in_features) feature vector

        Returns:
            regression: (B, 1) severity score
            classification: (B, num_classes) logits
        """
        return self.head(features)


def estimate_severity_from_mask(
    mask: torch.Tensor,
    lesion_class: int = 2,
    leaf_class: int = 1,
) -> torch.Tensor:
    """
    Estimate severity as the ratio of lesion area to total leaf area
    from a segmentation mask.

    Args:
        mask: (B, H, W) integer mask with class labels
        lesion_class: integer label for lesion pixels
        leaf_class: integer label for healthy leaf pixels

    Returns:
        severity: (B,) float tensor in [0, 1]
    """
    lesion_area = (mask == lesion_class).float().sum(dim=(1, 2))
    leaf_area = (mask == leaf_class).float().sum(dim=(1, 2))
    total_plant = lesion_area + leaf_area

    severity = torch.where(
        total_plant > 0,
        lesion_area / total_plant,
        torch.zeros_like(lesion_area),
    )
    return severity


def severity_score_to_class(scores: torch.Tensor) -> torch.Tensor:
    """
    Convert continuous severity scores to discrete classes.

    0.0-0.33 -> 0 (low)
    0.33-0.66 -> 1 (medium)
    0.66-1.0  -> 2 (high)
    """
    classes = torch.zeros_like(scores, dtype=torch.long)
    classes[scores >= 0.33] = 1
    classes[scores >= 0.66] = 2
    return classes
