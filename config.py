"""
config.py
=========
Centralized configuration for the DeepLabV3+ with Xception segmentation pipeline.

All hyperparameters, file paths, hardware toggles, and class mappings live here.
No "magic numbers" should appear anywhere else in the codebase — always import from here.

Primary constraint: inference must run at ≤ 49 ms per image (TARGET_LATENCY_MS).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Project Root
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetConfig:
    """Dataset paths and class configuration."""

    # Root of the Pascal VOC–style dataset
    # Layout expected:
    #   DATA_ROOT/
    #     JPEGImages/          ← RGB images (*.jpg or *.png)
    #     SegmentationClass/   ← Palette-indexed PNGs (0-based class IDs)
    #     ImageSets/Segmentation/
    #       train.txt          ← newline-separated stem names
    #       val.txt
    data_root: Path = PROJECT_ROOT / "data"
    train_split: str = "train"
    val_split: str = "val"

    # Input resolution fed to the model (H, W)
    # 512×512 balances accuracy and latency; reduce to 384×384 if still over 49 ms.
    image_size: Tuple[int, int] = (512, 512)

    # 10-class mapping: index → human-readable label
    # Adjust to match your dataset's palette encoding.
    class_names: Tuple[str, ...] = (
        "background",
        "aeroplane",
        "bicycle",
        "bird",
        "boat",
        "bottle",
        "bus",
        "car",
        "cat",
        "chair",
    )

    num_classes: int = 10

    # Pixel value in mask PNGs that marks "ignore / void"
    ignore_index: int = 255


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    """Architecture toggles."""

    # Output stride controls how aggressively the backbone downsamples.
    # 16 → faster, slightly less accurate.  8 → more accurate, slower.
    # For the 49-ms target, keep at 16.
    output_stride: int = 16

    # ASPP dilation rates — correspond to output_stride=16
    aspp_dilations: Tuple[int, ...] = (6, 12, 18)

    # Xception backbone depth: "entry" only (smaller) or "full" (all blocks)
    # Use "entry" when TensorRT is unavailable and you need raw speed.
    backbone_depth: str = "full"   # "full" | "entry"

    # Freeze backbone weights for the first N epochs (transfer learning warm-up)
    freeze_backbone_epochs: int = 0

    # Pretrained ImageNet weights path; None → random init
    pretrained_backbone: str | None = None

    # Decoder intermediate channels
    decoder_channels: int = 256
    low_level_channels: int = 48   # channels after projecting low-level features


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters."""

    # --- Core ---
    num_epochs: int = 80
    batch_size: int = 8          # tuned so GPU memory ≤ 90 % with AMP
    num_workers: int = 4
    pin_memory: bool = True
    seed: int = 42

    # --- Optimiser ---
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    # Poly-LR schedule: lr × (1 - step/total_steps)^power
    lr_power: float = 0.9

    # --- Loss ---
    # Cross-entropy weights can be set to handle class imbalance;
    # None → uniform weights.
    class_weights: List[float] | None = None

    # --- AMP ---
    # Automatic Mixed Precision cuts memory ≈ 40 % and speeds training ≈ 1.6×.
    use_amp: bool = True

    # --- Checkpointing ---
    checkpoint_dir: Path = PROJECT_ROOT / "checkpoints"
    best_model_name: str = "best_model.pth"
    save_every_n_epochs: int = 10   # periodic backup regardless of IoU

    # --- Logging ---
    log_dir: Path = PROJECT_ROOT / "logs"
    log_file: str = "train.log"


# ---------------------------------------------------------------------------
# Inference / Optimization
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InferenceConfig:
    """Speed-critical inference settings."""

    # Hard latency ceiling; test.py raises RuntimeError if exceeded.
    target_latency_ms: float = 49.0

    # Number of warmup forward passes before benchmarking (GPU cache effects)
    warmup_runs: int = 10

    # Number of timed runs for averaging
    benchmark_runs: int = 100

    # --- TensorRT ---
    # Set to True only when nvidia-tensorrt is installed and an NVIDIA GPU is present.
    use_tensorrt: bool = False
    trt_engine_path: Path = PROJECT_ROOT / "checkpoints" / "model_fp16.trt"
    trt_fp16: bool = True          # FP16 precision for maximum speed
    trt_int8: bool = False         # INT8 requires calibration data
    trt_workspace_gb: int = 4      # max GPU workspace for TRT optimisation

    # --- ONNX (intermediate for TRT or standalone runtime) ---
    use_onnx: bool = False
    onnx_model_path: Path = PROJECT_ROOT / "checkpoints" / "model.onnx"
    onnx_opset: int = 17

    # --- torch.compile (PyTorch 2.x) ---
    # Fastest pure-PyTorch path when TensorRT is unavailable.
    use_torch_compile: bool = True
    torch_compile_mode: str = "reduce-overhead"   # "default" | "reduce-overhead" | "max-autotune"

    # Batch size during inference (latency measured at batch_size=1 for real-time)
    batch_size: int = 1


# ---------------------------------------------------------------------------
# Composed config object (import this everywhere)
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """Top-level project configuration."""
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


# Singleton — import CFG in every module
CFG = Config()

# Ensure output directories exist at import time
CFG.train.checkpoint_dir.mkdir(parents=True, exist_ok=True)
CFG.train.log_dir.mkdir(parents=True, exist_ok=True)
