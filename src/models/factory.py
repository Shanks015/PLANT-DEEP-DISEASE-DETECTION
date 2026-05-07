"""
Model factory: builds the complete model from config.

Handles all combinations:
    - Baseline classifier (backbone + classification head)
    - With segmentation (U-Net encoder-decoder + classification)
    - With DANN (backbone + classifier + domain discriminator)
    - With severity head (additional regression/classification head)
    - CNN-Transformer hybrid (custom architecture)
"""

import torch
import torch.nn as nn

from .backbone import get_backbone
from .classifier import ClassificationHead, PlantDiseaseClassifier
from .segmentation import SegmentationModel
from .hybrid import CNNTransformerHybrid
from .severity import SeverityHead
from .dann import DANNModel


def build_model(config) -> nn.Module:
    """
    Build the complete model from config.

    Args:
        config: DotDict configuration

    Returns:
        nn.Module: the complete model
    """
    model_cfg = config.model
    backbone_name = model_cfg.get("backbone", "resnet18")
    num_classes = model_cfg.get("num_classes", 38)
    dropout = model_cfg.get("dropout", 0.3)
    pretrained = model_cfg.get("pretrained", True)

    use_seg = model_cfg.get("use_segmentation", False)
    use_severity = model_cfg.get("use_severity", False)
    use_dann = model_cfg.get("use_dann", False)

    # -- Hybrid CNN-Transformer --
    if backbone_name == "hybrid" and not use_seg:
        hcfg = model_cfg.get("hybrid", {})
        model = CNNTransformerHybrid(
            num_classes=num_classes,
            cnn_channels=hcfg.get("cnn_channels", 64),
            num_transformer_blocks=hcfg.get("num_transformer_blocks", 2),
            transformer_dim=hcfg.get("transformer_dim", 128),
            num_heads=hcfg.get("num_heads", 4),
            mlp_ratio=hcfg.get("mlp_ratio", 2.0),
            use_depthwise=hcfg.get("use_depthwise", True),
            dropout=dropout,
        )
        feature_dim = model.feature_dim

        # Optionally wrap with severity head
        if use_severity:
            scfg = model_cfg.get("severity", {})
            model.severity_head = SeverityHead(
                feature_dim,
                mode=scfg.get("mode", "classification"),
                num_classes=scfg.get("num_classes", 3),
            )

        # Optionally wrap with DANN
        if use_dann:
            dcfg = model_cfg.get("dann", {})
            classifier = model.head
            model.head = nn.Identity()  # remove classifier from hybrid
            model = DANNModel(
                feature_extractor=model,
                classifier=classifier,
                feature_dim=feature_dim,
                hidden_dim=dcfg.get("hidden_dim", 256),
                lambda_max=dcfg.get("lambda_max", 1.0),
            )

        _print_model_summary(model, backbone_name)
        return model

    # -- Segmentation model (includes Hybrid+Seg support) --
    if use_seg:
        scfg_seg = model_cfg.get("segmentation", {})
        
        # If hybrid, we need the backbone instance first
        backbone_instance = None
        if backbone_name == "hybrid":
            hcfg = model_cfg.get("hybrid", {})
            backbone_instance = CNNTransformerHybrid(
                num_classes=num_classes,
                cnn_channels=hcfg.get("cnn_channels", 64),
                num_transformer_blocks=hcfg.get("num_transformer_blocks", 2),
                transformer_dim=hcfg.get("transformer_dim", 128),
                num_heads=hcfg.get("num_heads", 4),
                mlp_ratio=hcfg.get("mlp_ratio", 2.0),
                use_depthwise=hcfg.get("use_depthwise", True),
                dropout=dropout,
            )
            backbone_instance.head = nn.Identity() # encoder doesn't need its own head

        seg_model = SegmentationModel(
            backbone_name=backbone_name,
            pretrained=pretrained,
            num_seg_classes=scfg_seg.get("num_seg_classes", 3),
            decoder_channels=scfg_seg.get("decoder_channels", None),
            backbone_instance=backbone_instance,
        )
        feature_dim = seg_model.feature_dim

        # Add classification head
        cls_head = ClassificationHead(feature_dim, num_classes, dropout)

        # Species head (14 species)
        species_head = ClassificationHead(feature_dim, 14, dropout)

        # Severity head
        sev_head = None
        if use_severity:
            scfg = model_cfg.get("severity", {})
            sev_head = SeverityHead(
                feature_dim,
                mode=scfg.get("mode", "classification"),
                num_classes=scfg.get("num_classes", 3),
            )

        model = SegmentationClassificationModel(seg_model, cls_head, species_head, sev_head)
        
        # Optionally wrap with DANN (for seg+cls+dann)
        if use_dann:
            dcfg = model_cfg.get("dann", {})
            model = DANNModel(
                feature_extractor=model,  # The whole multi-task model
                classifier=nn.Identity(), # Not used for external domain mapping, DANN will use internal features
                feature_dim=feature_dim,
                hidden_dim=dcfg.get("hidden_dim", 256),
                lambda_max=dcfg.get("lambda_max", 1.0),
            )
            
        _print_model_summary(model, f"seg_{backbone_name}")
        return model

    # -- Standard classifier --
    backbone, feature_dim = get_backbone(backbone_name, pretrained)

    # Severity head
    sev_head = None
    if use_severity:
        scfg = model_cfg.get("severity", {})
        sev_head = SeverityHead(
            feature_dim,
            mode=scfg.get("mode", "classification"),
            num_classes=scfg.get("num_classes", 3),
        )

    # DANN wrapping
    if use_dann:
        dcfg = model_cfg.get("dann", {})
        classifier = ClassificationHead(feature_dim, num_classes, dropout)
        model = DANNModel(
            feature_extractor=backbone,
            classifier=classifier,
            feature_dim=feature_dim,
            hidden_dim=dcfg.get("hidden_dim", 256),
            lambda_max=dcfg.get("lambda_max", 1.0),
        )
        _print_model_summary(model, f"dann_{backbone_name}")
        return model

    # Plain classifier
    model = PlantDiseaseClassifier(
        backbone=backbone,
        feature_dim=feature_dim,
        num_classes=num_classes,
        dropout=dropout,
        severity_head=sev_head,
    )
    _print_model_summary(model, backbone_name)
    return model


class SegmentationClassificationModel(nn.Module):
    """Wrapper that combines segmentation + classification + species + severity."""

    def __init__(
        self,
        seg_model: SegmentationModel,
        classifier: ClassificationHead,
        species_head: ClassificationHead | None = None,
        severity_head: SeverityHead | None = None,
    ):
        super().__init__()
        self.seg_model = seg_model
        self.classifier = classifier
        self.species_head = species_head
        self.severity_head = severity_head
        self.feature_dim = seg_model.feature_dim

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

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        seg_out = self.seg_model(x)
        features = seg_out["features"]

        class_logits = self.classifier(features)
        
        output = {
            "seg_logits": seg_out["seg_logits"],
            "class_logits": class_logits,
            "features": features,
        }

        if self.species_head is not None:
            species_logits = self.species_head(features)
            output["species_logits"] = species_logits
            
            # Neural Arbitration: If evaluating/inferencing, we can mask the logits
            # However, for training we want raw logits for backprop.
            # We'll apply arbitration logic in the inference side or here if not training
            if not self.training:
                # 1. Get predicted species
                pred_species = species_logits.argmax(dim=1) # (B,)
                
                # 2. Zero out diseases that don't belong to the species
                # For each sample, only valid diseases for its predicted species remain
                # This is a bit slow for batch, but batch sizes are small.
                mask = torch.zeros_like(class_logits)
                for i in range(class_logits.size(0)):
                    # Get diseases belonging to predicted species i
                    valid_diseases = (self.class_to_species == pred_species[i])
                    mask[i, valid_diseases] = 1.0
                
                # Apply mask (very small value for invalid classes)
                output["class_logits"] = class_logits + (1.0 - mask) * -1e9

        if self.severity_head is not None:
            output["severity"] = self.severity_head(features)

        return output


def _print_model_summary(model: nn.Module, name: str) -> None:
    """Print model parameter count."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  [Model Summary]  Model: {name}")
    print(f"     Total params:     {total:>12,}")
    print(f"     Trainable params: {trainable:>12,}")
    print(f"     Size (MB):        {total * 4 / 1e6:>12.1f}\n")
