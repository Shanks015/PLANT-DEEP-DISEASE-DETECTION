"""
Pretrained backbone loader.

Provides a unified interface to load feature extractors from
torchvision/timm with the classification head removed.
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models


def get_backbone(name: str, pretrained: bool = True) -> tuple[nn.Module, int]:
    """
    Load a pretrained backbone and return (feature_extractor, feature_dim).

    Supported backbones:
        - resnet18       (11.7M params, 512-dim features)
        - mobilenetv2    (3.4M params,  1280-dim features)
        - efficientnet_b0 (5.3M params, 1280-dim features)
        - vit_tiny       (5.7M params,  192-dim features via timm)

    Returns:
        backbone: nn.Module (no classification head)
        feature_dim: int (feature vector size after global pooling)
    """
    name = name.lower().replace("-", "_")

    if name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        feature_dim = model.fc.in_features
        model.fc = nn.Identity()  # remove classifier
        return model, feature_dim

    elif name == "mobilenetv2":
        weights = tv_models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = tv_models.mobilenet_v2(weights=weights)
        feature_dim = model.classifier[1].in_features
        model.classifier = nn.Identity()
        return model, feature_dim

    elif name == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        feature_dim = model.classifier[1].in_features
        model.classifier = nn.Identity()
        return model, feature_dim

    elif name == "vit_tiny":
        try:
            import timm
            model = timm.create_model(
                "vit_tiny_patch16_224", pretrained=pretrained, num_classes=0
            )
            feature_dim = model.embed_dim
            return model, feature_dim
        except ImportError:
            raise ImportError("Install timm for ViT backbones: pip install timm")

    else:
        raise ValueError(
            f"Unknown backbone: {name}. "
            f"Supported: resnet18, mobilenetv2, efficientnet_b0, vit_tiny"
        )


def get_backbone_with_features(name: str, pretrained: bool = True) -> tuple[nn.Module, int, list[int]]:
    """
    Load backbone and also return intermediate feature channel sizes
    for U-Net skip connections.

    Returns:
        backbone, final_feature_dim, encoder_channels (list of channel sizes per stage)
    """
    name = name.lower().replace("-", "_")

    if name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        encoder_channels = [64, 64, 128, 256, 512]  # after each stage
        feature_dim = 512
        return model, feature_dim, encoder_channels

    elif name == "mobilenetv2":
        weights = tv_models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = tv_models.mobilenet_v2(weights=weights)
        encoder_channels = [16, 24, 32, 96, 1280]
        feature_dim = 1280
        return model, feature_dim, encoder_channels

    elif name == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        encoder_channels = [16, 24, 40, 112, 1280]
        feature_dim = 1280
        return model, feature_dim, encoder_channels

    else:
        raise ValueError(
            f"Backbone '{name}' does not support feature extraction for segmentation. "
            f"Use resnet18, mobilenetv2, or efficientnet_b0."
        )
