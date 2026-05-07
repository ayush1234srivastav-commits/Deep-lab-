"""
model.py
========
DeepLabV3+ with a custom Xception backbone built entirely in PyTorch.

Architecture overview:
  [Input 3×H×W]
      │
  ┌───▼──────────────────────────────┐
  │  Xception Entry Flow             │  → low-level features (C2, 256ch)
  │  Xception Middle Flow ×16        │
  │  Xception Exit Flow              │  → high-level features  (2048ch)
  └────────────────┬─────────────────┘
                   │
            ┌──────▼──────┐
            │    ASPP     │  dilated convs at {6,12,18} + GAP branch
            └──────┬──────┘
                   │ 256ch
            ┌──────▼──────┐
            │   Decoder   │  4× upsample → concat low-level → refine
            └──────┬──────┘
                   │
            ┌──────▼──────┐
            │  Classifier │  1×1 → num_classes logits
            └─────────────┘

Output stride: controlled via `output_stride` in config (8 or 16).
  - 16 → faster, used for 49 ms target.
  - 8  → higher IoU, may exceed latency budget without TensorRT.

Freezing: call model.freeze_backbone() / model.unfreeze_backbone() or set
  CFG.model.freeze_backbone_epochs > 0 to warm-up the decoder only.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CFG

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------

class SeparableConv2d(nn.Module):
    """
    Depthwise-separable convolution: depthwise → pointwise.

    Used throughout the Xception backbone to reduce FLOPs compared with
    standard convolutions while preserving representational power.

    Args:
        in_channels:   Number of input feature-map channels.
        out_channels:  Number of output feature-map channels.
        kernel_size:   Spatial kernel size (int).
        stride:        Convolution stride.
        padding:       Zero-padding applied before the depthwise conv.
        dilation:      Atrous rate for the depthwise kernel.
        bias:          Whether to add a bias term.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding * dilation,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class XceptionBlock(nn.Module):
    """
    One Xception residual block: three SeparableConv2d layers + skip connection.

    Args:
        in_channels:   Channels into the block.
        out_channels:  Channels out of the block.
        num_reps:      Number of separable conv repetitions inside the block.
        stride:        Stride applied to the first separable conv.
        dilation:      Atrous rate for all separable convs in this block.
        start_with_relu: Whether to apply ReLU before the first conv.
        grow_first:    If True, expand channels on the first conv; else last.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_reps: int = 3,
        stride: int = 1,
        dilation: int = 1,
        start_with_relu: bool = True,
        grow_first: bool = True,
    ) -> None:
        super().__init__()

        if out_channels != in_channels or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = None  # type: ignore[assignment]

        layers: List[nn.Module] = []
        channels = in_channels
        if grow_first:
            mid = out_channels
        else:
            mid = in_channels

        for i in range(num_reps):
            if i == 0 and start_with_relu:
                layers.append(nn.ReLU(inplace=True))
            elif i > 0:
                layers.append(nn.ReLU(inplace=True))

            out_c = mid if i < num_reps - 1 else out_channels
            s = stride if i == num_reps - 1 else 1
            layers.append(
                SeparableConv2d(
                    channels, out_c,
                    kernel_size=3, stride=s,
                    padding=dilation, dilation=dilation,
                )
            )
            channels = out_c

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        residual = self.skip(x) if self.skip is not None else x
        return self.block(x) + residual


# ---------------------------------------------------------------------------
# Xception Backbone
# ---------------------------------------------------------------------------

class XceptionBackbone(nn.Module):
    """
    Modified Xception backbone for DeepLabV3+.

    Key modifications vs. original Xception-65:
      - Atrous convolutions replace strided convolutions in the exit/middle flow
        when output_stride < 32, preserving spatial resolution.
      - Returns two feature maps:
          low_level  → Entry-flow output  (256 ch, stride 4)
          high_level → Exit-flow output  (2048 ch, stride output_stride)

    Args:
        output_stride: Global output stride (8 or 16).
        depth:         "full" (all blocks) or "entry" (entry flow only, faster).
    """

    def __init__(
        self,
        output_stride: int = 16,
        depth: str = "full",
    ) -> None:
        super().__init__()

        if output_stride == 16:
            entry_block3_stride = 2
            middle_block_dilation = 1
            exit_block_dilations = (1, 2)
        elif output_stride == 8:
            entry_block3_stride = 1
            middle_block_dilation = 2
            exit_block_dilations = (2, 4)
        else:
            raise ValueError(f"output_stride must be 8 or 16, got {output_stride}")

        # ---- Entry Flow ----
        self.entry_stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.entry_block1 = XceptionBlock(64, 128, 2, stride=2, start_with_relu=False, grow_first=True)
        self.entry_block2 = XceptionBlock(128, 256, 2, stride=2, start_with_relu=True, grow_first=True)
        # ↑ low_level features exposed here (256 ch, stride 4 from input)
        self.entry_block3 = XceptionBlock(
            256, 728, 2,
            stride=entry_block3_stride,
            start_with_relu=True, grow_first=True,
        )

        # ---- Middle Flow (16 repetitions) ----
        if depth == "full":
            self.middle_flow = nn.Sequential(
                *[
                    XceptionBlock(
                        728, 728, 3,
                        stride=1,
                        dilation=middle_block_dilation,
                        start_with_relu=True, grow_first=True,
                    )
                    for _ in range(16)
                ]
            )
        else:
            # "entry" depth: skip middle flow for maximum speed
            self.middle_flow = nn.Identity()

        # ---- Exit Flow ----
        self.exit_block1 = XceptionBlock(
            728, 1024, 2,
            stride=1,
            dilation=exit_block_dilations[0],
            start_with_relu=True, grow_first=False,
        )
        self.exit_block2 = nn.Sequential(
            SeparableConv2d(1024, 1536, dilation=exit_block_dilations[1], padding=exit_block_dilations[1]),
            SeparableConv2d(1536, 1536, dilation=exit_block_dilations[1], padding=exit_block_dilations[1]),
            SeparableConv2d(1536, 2048, dilation=exit_block_dilations[1], padding=exit_block_dilations[1]),
        )

        self._backbone_layers: List[nn.Module] = [
            self.entry_stem,
            self.entry_block1,
            self.entry_block2,
            self.entry_block3,
            self.middle_flow,
            self.exit_block1,
            self.exit_block2,
        ]

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the Xception backbone.

        Returns:
            low_level:  Entry-flow features  [B, 256, H/4, W/4]
            high_level: Exit-flow features   [B, 2048, H/output_stride, W/output_stride]
        """
        x = self.entry_stem(x)
        x = self.entry_block1(x)
        low_level = self.entry_block2(x)   # ← tap for skip connection
        x = self.entry_block3(low_level)
        x = self.middle_flow(x)
        x = self.exit_block1(x)
        high_level = self.exit_block2(x)
        return low_level, high_level

    # ------------------------------------------------------------------
    def freeze(self) -> None:
        """Freeze all backbone parameters (grad disabled)."""
        for layer in self._backbone_layers:
            for param in layer.parameters():
                param.requires_grad = False
        logger.info("Backbone frozen.")

    def unfreeze(self) -> None:
        """Unfreeze all backbone parameters."""
        for layer in self._backbone_layers:
            for param in layer.parameters():
                param.requires_grad = True
        logger.info("Backbone unfrozen.")


# ---------------------------------------------------------------------------
# ASPP
# ---------------------------------------------------------------------------

class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling (ASPP) module.

    Aggregates multi-scale context via four parallel branches:
      1. 1×1 convolution (local context)
      2-4. 3×3 atrous convolutions at dilation rates d1, d2, d3
      5. Global average pooling → 1×1 conv → bilinear upsample

    Args:
        in_channels:  Channels from the backbone exit flow (2048).
        out_channels: Output channels per branch (default 256).
        dilations:    Tuple of three dilation rates.
    """

    def __init__(
        self,
        in_channels: int = 2048,
        out_channels: int = 256,
        dilations: Tuple[int, ...] = (6, 12, 18),
    ) -> None:
        super().__init__()

        # 1×1 conv
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Atrous convolutions
        self.atrous_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3,
                              padding=d, dilation=d, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for d in dilations
            ]
        )

        # Global average pooling branch
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Project concatenated branches → out_channels
        num_branches = 1 + len(dilations) + 1   # 1x1 + atrous + gap
        self.project = nn.Sequential(
            nn.Conv2d(num_branches * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        size = x.shape[2:]
        branches = [self.conv1x1(x)]
        for atrous in self.atrous_convs:
            branches.append(atrous(x))
        gap = self.global_avg_pool(x)
        gap = F.interpolate(gap, size=size, mode="bilinear", align_corners=False)
        branches.append(gap)
        return self.project(torch.cat(branches, dim=1))


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class Decoder(nn.Module):
    """
    DeepLabV3+ lightweight decoder.

    1. Project low-level features from 256 → 48 channels (reduce compute).
    2. Upsample ASPP output 4× → match low-level spatial resolution.
    3. Concatenate → two 3×3 separable convs → refine.
    4. Final 4× upsample is done in DeepLabV3Plus.forward() to output_size.

    Args:
        low_level_in:  Low-level feature channels (256 from Xception entry flow).
        low_level_out: Projected low-level channels (48 per paper).
        aspp_channels: ASPP output channels (256).
        num_classes:   Number of segmentation classes.
    """

    def __init__(
        self,
        low_level_in: int = 256,
        low_level_out: int = 48,
        aspp_channels: int = 256,
        num_classes: int = 10,
    ) -> None:
        super().__init__()

        self.low_level_project = nn.Sequential(
            nn.Conv2d(low_level_in, low_level_out, 1, bias=False),
            nn.BatchNorm2d(low_level_out),
            nn.ReLU(inplace=True),
        )

        self.refine = nn.Sequential(
            SeparableConv2d(aspp_channels + low_level_out, 256),
            SeparableConv2d(256, 256),
        )

        self.classifier = nn.Conv2d(256, num_classes, 1)

    def forward(
        self,
        aspp_out: torch.Tensor,
        low_level: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            aspp_out:   [B, 256, H/os, W/os]
            low_level:  [B, 256, H/4, W/4]

        Returns:
            logits: [B, num_classes, H/4, W/4]  (caller upsamples to H×W)
        """
        low_level = self.low_level_project(low_level)   # [B, 48, H/4, W/4]

        # Upsample ASPP output to match low-level spatial size
        aspp_up = F.interpolate(
            aspp_out,
            size=low_level.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat([aspp_up, low_level], dim=1)     # [B, 304, H/4, W/4]
        x = self.refine(x)                              # [B, 256, H/4, W/4]
        return self.classifier(x)                       # [B, C,   H/4, W/4]


# ---------------------------------------------------------------------------
# Full DeepLabV3+ Model
# ---------------------------------------------------------------------------

class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ with Xception backbone.

    This is the entry-point model class used by train.py and test.py.

    Args:
        num_classes:   Number of segmentation output classes.
        output_stride: Backbone output stride (8 or 16).
        backbone_depth: "full" or "entry" (see XceptionBackbone).

    Example::

        model = DeepLabV3Plus(num_classes=10, output_stride=16)
        logits = model(torch.randn(1, 3, 512, 512))  # → [1, 10, 512, 512]
    """

    def __init__(
        self,
        num_classes: int = CFG.dataset.num_classes,
        output_stride: int = CFG.model.output_stride,
        backbone_depth: str = CFG.model.backbone_depth,
    ) -> None:
        super().__init__()

        self.backbone = XceptionBackbone(
            output_stride=output_stride,
            depth=backbone_depth,
        )
        self.aspp = ASPP(
            in_channels=2048,
            out_channels=CFG.model.decoder_channels,
            dilations=CFG.model.aspp_dilations,
        )
        self.decoder = Decoder(
            low_level_in=256,
            low_level_out=CFG.model.low_level_channels,
            aspp_channels=CFG.model.decoder_channels,
            num_classes=num_classes,
        )

        logger.info(
            "DeepLabV3Plus created — output_stride=%d, backbone=%s, classes=%d",
            output_stride,
            backbone_depth,
            num_classes,
        )

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        End-to-end forward pass.

        Args:
            x: Input tensor [B, 3, H, W].

        Returns:
            Logits [B, num_classes, H, W] — same spatial size as input.
        """
        input_size = x.shape[2:]
        low_level, high_level = self.backbone(x)
        aspp_out = self.aspp(high_level)
        logits_small = self.decoder(aspp_out, low_level)   # [B, C, H/4, W/4]
        # Final upsample to original input resolution
        return F.interpolate(
            logits_small,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

    # ------------------------------------------------------------------
    def freeze_backbone(self) -> None:
        """Freeze backbone weights; only decoder + ASPP are trained."""
        self.backbone.freeze()

    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone weights for full fine-tuning."""
        self.backbone.unfreeze()

    def get_param_groups(
        self, backbone_lr_multiplier: float = 0.1
    ) -> List[Dict]:
        """
        Return parameter groups for the optimiser with backbone using a lower LR.

        Using a lower learning rate for the pre-trained backbone is standard
        practice in fine-tuning to avoid destroying pre-trained features.

        Args:
            backbone_lr_multiplier: Multiplier applied to CFG.train.learning_rate
                                    for backbone parameters (default 0.1).

        Returns:
            List of dicts compatible with torch.optim constructors.
        """
        backbone_params = list(self.backbone.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in self.parameters() if id(p) not in backbone_ids]

        return [
            {"params": backbone_params, "lr": CFG.train.learning_rate * backbone_lr_multiplier},
            {"params": head_params,     "lr": CFG.train.learning_rate},
        ]

    # ------------------------------------------------------------------
    def parameter_count(self) -> Dict[str, int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
