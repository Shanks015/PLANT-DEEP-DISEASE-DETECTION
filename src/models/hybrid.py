"""
Lightweight CNN-Transformer hybrid model (LSeTNet-inspired).

Architecture:
    1. CNN stem (depthwise separable convolutions) -> local features
    2. Lightweight Transformer blocks (efficient attention) -> global context
    3. Global average pooling -> classification head

Design goals:
    - < 5M parameters
    - < 1 GFLOP
    - Suitable for RTX 3050 training and edge deployment
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution: depthwise + pointwise."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size, stride, padding, groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pointwise(self.depthwise(x))))


class CNNStem(nn.Module):
    """
    Lightweight CNN stem that extracts local features.

    3 stages of depthwise separable convolutions with downsampling.
    Input: (B, 3, 224, 224) -> Output: (B, out_channels, 14, 14)
    """

    def __init__(self, out_channels: int = 64):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),   # /2 -> 112
            nn.BatchNorm2d(32),
            nn.GELU(),
            DepthwiseSeparableConv(32, 32),
        )
        self.stage2 = nn.Sequential(
            DepthwiseSeparableConv(32, 48, stride=2),                # /4 -> 56
            DepthwiseSeparableConv(48, 48),
        )
        self.stage3 = nn.Sequential(
            DepthwiseSeparableConv(48, out_channels, stride=2),      # /8 -> 28
            DepthwiseSeparableConv(out_channels, out_channels),
        )
        self.stage4 = nn.Sequential(
            DepthwiseSeparableConv(out_channels, out_channels, stride=2),  # /16 -> 14
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        x = self.stage1(x)
        features.append(x)  # /2 -> 112
        x = self.stage2(x)
        features.append(x)  # /4 -> 56
        x = self.stage3(x)
        features.append(x)  # /8 -> 28
        x = self.stage4(x)
        features.append(x)  # /16 -> 14
        return features


class EfficientAttention(nn.Module):
    """
    Efficient multi-head attention using depthwise convolution for
    query/key projections (reduces FLOPs vs standard linear projections).
    """

    def __init__(self, dim: int, num_heads: int = 4, use_depthwise: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        if use_depthwise:
            # Depthwise conv for Q, K, V (channel-wise projection)
            self.qkv = nn.Sequential(
                nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
                nn.BatchNorm2d(dim),
                nn.Conv2d(dim, dim * 3, 1, bias=False),
            )
        else:
            self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)

        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, self.num_heads, self.head_dim, H * W)
        qkv_list = torch.chunk(qkv, 3, dim=1)
        q, k, v = qkv_list[0].squeeze(1), qkv_list[1].squeeze(1), qkv_list[2].squeeze(1)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(B, C, H, W)

        return self.proj(out)


class TransformerBlock(nn.Module):
    """
    Lightweight transformer block operating on spatial feature maps.

    Uses efficient attention + depthwise conv FFN.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        use_depthwise: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = EfficientAttention(dim, num_heads, use_depthwise)

        self.norm2 = nn.BatchNorm2d(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, mlp_hidden, 1, bias=False),
            nn.GELU(),
            # Depthwise conv for local mixing
            nn.Conv2d(mlp_hidden, mlp_hidden, 3, padding=1, groups=mlp_hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(mlp_hidden, dim, 1, bias=False),
        )

        self.drop_path = nn.Identity()  # can add stochastic depth here

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class CNNTransformerHybrid(nn.Module):
    """
    Lightweight CNN-Transformer hybrid for plant disease classification.

    Architecture:
        CNN stem -> Transformer blocks -> Global pool -> Head(s)

    Args:
        num_classes: number of disease classes
        cnn_channels: output channels of CNN stem
        num_transformer_blocks: number of transformer blocks
        transformer_dim: dimension of transformer (must match cnn_channels)
        num_heads: number of attention heads
        mlp_ratio: FFN expansion ratio
        use_depthwise: use depthwise-separable attention
        dropout: classification head dropout
    """

    def __init__(
        self,
        num_classes: int = 38,
        cnn_channels: int = 64,
        num_transformer_blocks: int = 2,
        transformer_dim: int = 128,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        use_depthwise: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()

        # CNN stem for local feature extraction
        self.stem = CNNStem(out_channels=cnn_channels)

        # Channel projection if cnn_channels != transformer_dim
        self.proj = nn.Identity()
        if cnn_channels != transformer_dim:
            self.proj = nn.Sequential(
                nn.Conv2d(cnn_channels, transformer_dim, 1, bias=False),
                nn.BatchNorm2d(transformer_dim),
                nn.GELU(),
            )

        # Transformer blocks for global context
        self.transformer = nn.Sequential(*[
            TransformerBlock(
                dim=transformer_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                use_depthwise=use_depthwise,
            )
            for _ in range(num_transformer_blocks)
        ])

        # Global average pooling + classification
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.feature_dim = transformer_dim

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(transformer_dim, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Returns the list of multi-scale features for segmentation."""
        features_list = self.stem(x)
        x = features_list[-1]
        x = self.proj(x)
        x = self.transformer(x)
        features_list.append(x)
        return features_list

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features_list = self.forward_features(x)
        x = features_list[-1]

        # Pool and classify
        features = self.flatten(self.gap(x))
        logits = self.head(features)

        return {
            "class_logits": logits,
            "features": features,
            "features_list": features_list,
        }
