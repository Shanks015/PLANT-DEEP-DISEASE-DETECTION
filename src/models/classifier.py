"""
Classification and severity estimation heads.
"""

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """Simple classification head with optional dropout."""

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class PlantDiseaseClassifier(nn.Module):
    """
    Full classification model: backbone -> global pool -> classification head.

    Optionally includes a severity head.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int,
        dropout: float = 0.3,
        severity_head: nn.Module | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.classifier = ClassificationHead(feature_dim, num_classes, dropout)
        self.severity_head = severity_head
        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)

        # Handle different backbone output shapes
        if features.dim() == 4:
            features = self.pool(features)
            features = self.flatten(features)
        elif features.dim() == 2:
            pass  # already pooled (e.g., ViT)

        output = {"class_logits": self.classifier(features)}

        if self.severity_head is not None:
            output["severity"] = self.severity_head(features)

        output["features"] = features
        return output
