"""
Domain-Adversarial Neural Network (DANN) module.

Implements gradient reversal for unsupervised domain adaptation between
PlantVillage (lab) and PlantDoc (field) domains.

Reference: Ganin et al., "Domain-Adversarial Training of Neural Networks" (2016)
"""

import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer: forward pass is identity,
    backward pass negates the gradient (scaled by lambda).
    """

    @staticmethod
    def forward(ctx, x, lambda_val):
        ctx.lambda_val = lambda_val
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_val * grad_output, None


class GradientReversalLayer(nn.Module):
    """Wraps the gradient reversal function as an nn.Module."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, lambda_val: float = 1.0) -> torch.Tensor:
        return GradientReversalFunction.apply(x, lambda_val)


class DomainDiscriminator(nn.Module):
    """
    MLP domain discriminator that predicts the domain label
    (0 = PlantVillage, 1 = PlantDoc).
    """

    def __init__(self, in_features: int, hidden_dim: int = 256):
        super().__init__()
        self.discriminator = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),  # binary classification
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Returns (B, 1) domain logits."""
        return self.discriminator(features)


class DANNModel(nn.Module):
    """
    Domain-Adversarial Neural Network wrapper.

    Combines:
        - Feature extractor (any backbone)
        - Task classifier (disease classification)
        - Domain discriminator (with gradient reversal)

    The domain discriminator uses gradient reversal to encourage the
    feature extractor to learn domain-invariant representations.

    Args:
        feature_extractor: backbone model that returns features
        classifier: classification head
        feature_dim: dimension of feature vectors
        hidden_dim: hidden dimension for domain discriminator
        lambda_max: maximum lambda for gradient reversal scheduling
    """

    def __init__(
        self,
        feature_extractor: nn.Module,
        classifier: nn.Module,
        feature_dim: int,
        hidden_dim: int = 256,
        lambda_max: float = 1.0,
    ):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.classifier = classifier
        self.grl = GradientReversalLayer()
        self.domain_discriminator = DomainDiscriminator(feature_dim, hidden_dim)
        self.lambda_max = lambda_max
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()

    def get_lambda(self, epoch: int, total_epochs: int, warmup_epochs: int = 5) -> float:
        """
        Schedule lambda with progressive ramp-up.

        Lambda = 0 for warmup epochs, then linearly increases to lambda_max.
        """
        if epoch < warmup_epochs:
            return 0.0
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        # Smooth scheduling (from DANN paper)
        return float(self.lambda_max * (2.0 / (1.0 + torch.exp(torch.tensor(-10.0 * progress)).item()) - 1.0))

    def forward(
        self,
        x: torch.Tensor,
        lambda_val: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: input images (B, 3, H, W)
            lambda_val: gradient reversal strength

        Returns:
            dict with class_logits, domain_logits, and features
        """
        extractor_out = self.feature_extractor(x)
        
        # Initialize output dict with extractor results if it's a dict
        if isinstance(extractor_out, dict):
            output = extractor_out.copy()
            features = extractor_out["features"]
        else:
            output = {}
            features = extractor_out

        # Handle 4D feature maps (CNN backbones)
        if features.dim() == 4:
            features = self.pool(features)
            features = self.flatten(features)
        
        # Ensure features are in the output
        output["features"] = features

        # Task classification
        # If classifier is Identity (as in multi-task case), we expect class_logits to already be in output
        logits = self.classifier(features)
        if not isinstance(self.classifier, nn.Identity) or "class_logits" not in output:
            output["class_logits"] = logits

        # Domain classification (reversed gradient flow)
        reversed_features = self.grl(features, lambda_val)
        output["domain_logits"] = self.domain_discriminator(reversed_features)

        return output
