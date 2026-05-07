"""
U-Net style encoder-decoder for leaf/lesion segmentation.

Uses a pretrained backbone as encoder with skip connections to a
lightweight decoder. Outputs a pixel-wise segmentation mask
(background / leaf / lesion).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from .hybrid import CNNTransformerHybrid


class DecoderBlock(nn.Module):
    """Single U-Net decoder block: upsample + concat skip + 2x conv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.upsample(x)
        if skip is not None:
            # Ensure spatial alignment for skip connection (needed for ONNX tracing)
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
            x = torch.cat([x, skip], dim=1)
        return self.conv_block(x)


class ResNet18Encoder(nn.Module):
    """ResNet-18 encoder that returns multi-scale feature maps."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = tv_models.resnet18(weights=weights)

        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)   # /2, 64
        self.pool = resnet.maxpool                                          # /4
        self.layer1 = resnet.layer1  # /4,  64
        self.layer2 = resnet.layer2  # /8,  128
        self.layer3 = resnet.layer3  # /16, 256
        self.layer4 = resnet.layer4  # /32, 512

        self.channels = [64, 64, 128, 256, 512]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        x = self.stem(x)
        features.append(x)          # skip0: 64 ch, /2
        x = self.pool(x)
        x = self.layer1(x)
        features.append(x)          # skip1: 64 ch, /4
        x = self.layer2(x)
        features.append(x)          # skip2: 128 ch, /8
        x = self.layer3(x)
        features.append(x)          # skip3: 256 ch, /16
        x = self.layer4(x)
        features.append(x)          # bottleneck: 512 ch, /32
        return features


class HybridEncoder(nn.Module):
    """
    Encoder that wraps CNNTransformerHybrid for segmentation.
    Returns multi-scale features for U-Net skip connections.
    """

    def __init__(self, hybrid_model: CNNTransformerHybrid):
        super().__init__()
        self.hybrid = hybrid_model
        
        # Dynamically determine channels by doing a dummy forward pass
        self.channels = self._get_channels()

    def _get_channels(self):
        self.hybrid.eval()
        device = next(self.hybrid.parameters()).device
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, 256, 256).to(device)
            features = self.hybrid.forward_features(dummy_input)
            channels = [f.shape[1] for f in features]
        return channels

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # Run hybrid features only (skips head)
        return self.hybrid.forward_features(x)


class UNetDecoder(nn.Module):
    """Lightweight U-Net decoder with configurable channels."""

    def __init__(
        self,
        encoder_channels: list[int],
        decoder_channels: list[int] | None = None,
    ):
        super().__init__()
        if decoder_channels is None:
            decoder_channels = [256, 128, 64, 32]

        # Build decoder blocks (bottleneck -> skip3 -> skip2 -> skip1 -> skip0)
        self.blocks = nn.ModuleList()

        # First block: bottleneck -> decoder
        in_ch = encoder_channels[-1]
        for i, out_ch in enumerate(decoder_channels):
            skip_idx = len(encoder_channels) - 2 - i
            skip_ch = encoder_channels[skip_idx] if skip_idx >= 0 else 0
            self.blocks.append(DecoderBlock(in_ch, skip_ch, out_ch))
            in_ch = out_ch

        self.output_channels = decoder_channels[-1]

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        x = features[-1]  # bottleneck
        skips = features[:-1][::-1]  # reverse skip connections

        for i, block in enumerate(self.blocks):
            skip = skips[i] if i < len(skips) else None
            x = block(x, skip)

        return x


class SegmentationModel(nn.Module):
    """
    Full segmentation model with encoder-decoder + optional classification.

    Outputs:
        - seg_mask: (B, num_seg_classes, H, W) segmentation logits
        - features: (B, feature_dim) pooled features for classification
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        num_seg_classes: int = 3,
        decoder_channels: list[int] | None = None,
        backbone_instance: nn.Module | None = None,
    ):
        super().__init__()

        # Build encoder
        if backbone_name == "resnet18":
            self.encoder = ResNet18Encoder(pretrained)
            encoder_channels = self.encoder.channels
        elif backbone_name == "hybrid" and backbone_instance is not None:
            self.encoder = HybridEncoder(backbone_instance)
            encoder_channels = self.encoder.channels
        else:
            raise ValueError(f"Fragmentation encoder '{backbone_name}' requires valid backbone_instance if hybrid.")

        # Build decoder
        self.decoder = UNetDecoder(encoder_channels, decoder_channels)

        # Segmentation head
        self.seg_head = nn.Conv2d(self.decoder.output_channels, num_seg_classes, 1)

        # Feature pooling for classification
        self.feature_dim = encoder_channels[-1]
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        input_size = x.shape[2:]

        # Encode
        features = self.encoder(x)

        # Decode for segmentation
        decoded = self.decoder(features)
        seg_logits = self.seg_head(decoded)

        # Upsample to input resolution
        seg_logits = F.interpolate(seg_logits, size=input_size, mode="bilinear", align_corners=False)

        # Pool bottleneck features for classification
        pooled = self.gap(features[-1])
        pooled = self.flatten(pooled)

        return {
            "seg_logits": seg_logits,
            "features": pooled,
        }


class DiceLoss(nn.Module):
    """Dice loss for segmentation training."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C, H, W) raw segmentation logits
            targets: (B, H, W) integer class labels
        """
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        # One-hot encode targets
        targets_oh = F.one_hot(targets.long(), num_classes).permute(0, 3, 1, 2).float()

        # Compute per-class dice
        dims = (0, 2, 3)
        intersection = (probs * targets_oh).sum(dims)
        union = probs.sum(dims) + targets_oh.sum(dims)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()
