"""
train.py
========
Training loop for the DeepLabV3+ / Xception segmentation pipeline.

Features:
  - Poly-LR schedule with configurable power.
  - Automatic Mixed Precision (AMP) via torch.cuda.amp.
  - Checkpoint saving: best model (by val mIoU) + periodic backups.
  - Backbone freeze warm-up for N epochs.
  - Full Python logging (no print statements).
  - argparse CLI for overriding config values at launch.
  - Reproducibility seed utility.

Usage:
    python train.py
    python train.py --epochs 100 --batch-size 4 --lr 5e-5 --no-amp
    python train.py --resume checkpoints/best_model.pth
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from config import CFG
from dataset import build_dataloaders
from model import DeepLabV3Plus

# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------

def setup_logging(log_dir: Path, log_file: str) -> None:
    """
    Configure the root logger to write to both stdout and a rotating log file.

    Args:
        log_dir:  Directory where the log file will be written.
        log_file: Base filename for the log (e.g. "train.log").
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_file

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, mode="a", encoding="utf-8"),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt,
                        datefmt=datefmt, handlers=handlers)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """
    Set random seeds for full reproducibility across Python, NumPy, and PyTorch.

    Note: CUDA determinism also requires setting CUBLAS_WORKSPACE_CONFIG, which
    can reduce throughput. It is omitted here for training speed; enable for
    strict reproduction runs.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True    # cudnn auto-tuner on (faster)
    torch.backends.cudnn.deterministic = False  # allow nondeterministic for speed
    logger.info("Random seed set to %d", seed)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class SegmentationMetrics:
    """
    Running confusion-matrix accumulator for mIoU computation.

    Args:
        num_classes:  Number of segmentation classes.
        ignore_index: Class ID to exclude from metric calculations.
        device:       Torch device where tensors live.
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device
        self.reset()

    def reset(self) -> None:
        """Zero the confusion matrix."""
        self.confusion_matrix = torch.zeros(
            self.num_classes, self.num_classes,
            dtype=torch.long, device=self.device,
        )

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """
        Accumulate predictions into the confusion matrix.

        Args:
            pred:   Predicted class indices [B, H, W] (int64).
            target: Ground-truth class indices [B, H, W] (int64).
        """
        mask = target != self.ignore_index
        pred_flat = pred[mask].view(-1)
        target_flat = target[mask].view(-1)

        # Clamp to valid range to avoid index errors from corrupted masks
        pred_flat = pred_flat.clamp(0, self.num_classes - 1)
        target_flat = target_flat.clamp(0, self.num_classes - 1)

        indices = self.num_classes * target_flat + pred_flat
        counts = torch.bincount(indices, minlength=self.num_classes ** 2)
        self.confusion_matrix += counts.view(self.num_classes, self.num_classes)

    def compute_iou(self) -> Tuple[torch.Tensor, float]:
        """
        Compute per-class IoU and mean IoU from the accumulated confusion matrix.

        Returns:
            per_class_iou: [num_classes] tensor of per-class IoU values.
            mean_iou:      Scalar mIoU (NaN classes excluded from mean).
        """
        cm = self.confusion_matrix.float()
        intersection = torch.diag(cm)
        union = cm.sum(dim=1) + cm.sum(dim=0) - intersection
        iou = intersection / union.clamp(min=1e-6)
        # Exclude classes that never appear in ground truth
        valid = cm.sum(dim=1) > 0
        mean_iou = iou[valid].mean().item()
        return iou, mean_iou


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def build_criterion(
    class_weights: Optional[list] = None,
    ignore_index: int = CFG.dataset.ignore_index,
    device: torch.device = torch.device("cpu"),
) -> nn.CrossEntropyLoss:
    """
    Build the segmentation loss function.

    Cross-entropy with optional class weighting to handle imbalanced datasets.

    Args:
        class_weights: List of per-class weights (len == num_classes) or None.
        ignore_index:  Pixel class ID excluded from loss (void / border).
        device:        Torch device for weight tensor.

    Returns:
        A configured CrossEntropyLoss instance.
    """
    weights = None
    if class_weights is not None:
        weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weights, ignore_index=ignore_index)


# ---------------------------------------------------------------------------
# LR Schedule
# ---------------------------------------------------------------------------

def poly_lr(
    optimizer: torch.optim.Optimizer,
    current_step: int,
    total_steps: int,
    initial_lr: float,
    power: float = 0.9,
) -> float:
    """
    Apply polynomial learning rate decay in-place.

    lr = initial_lr × (1 - current_step / total_steps) ** power

    Args:
        optimizer:    The PyTorch optimiser.
        current_step: Current global training step.
        total_steps:  Total number of training steps.
        initial_lr:   Base learning rate at step 0.
        power:        Polynomial exponent (0.9 is standard for DeepLab).

    Returns:
        The new learning rate scalar.
    """
    factor = max((1.0 - current_step / total_steps) ** power, 1e-6)
    new_lr = initial_lr * factor
    for group in optimizer.param_groups:
        # Each group may have its own initial lr (backbone vs head)
        group_initial = group.get("initial_lr", initial_lr)
        group["lr"] = group_initial * factor
    return new_lr


# ---------------------------------------------------------------------------
# Train / Val Steps
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    global_step: int,
    total_steps: int,
    initial_lr: float,
    lr_power: float,
) -> Tuple[float, int]:
    """
    Run one full training epoch.

    Args:
        model:        The segmentation model.
        loader:       Training DataLoader.
        optimizer:    Optimiser (SGD / Adam).
        criterion:    Loss function.
        scaler:       GradScaler for AMP (no-op if use_amp=False).
        device:       Target device.
        use_amp:      Whether to use Automatic Mixed Precision.
        epoch:        Current epoch index (0-based) for logging.
        global_step:  Running global step counter (across epochs).
        total_steps:  Total training steps (for poly-LR).
        initial_lr:   Base learning rate.
        lr_power:     Poly-LR exponent.

    Returns:
        (avg_loss, updated_global_step)
    """
    model.train()
    total_loss = 0.0
    num_batches = len(loader)

    for batch_idx, batch in enumerate(loader):
        images: torch.Tensor = batch["image"].to(device, non_blocking=True)
        masks: torch.Tensor = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            logits = model(images)                     # [B, C, H, W]
            loss: torch.Tensor = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        # Poly-LR: update every step
        poly_lr(optimizer, global_step, total_steps, initial_lr, lr_power)
        global_step += 1
        total_loss += loss.item()

        if batch_idx % 20 == 0:
            current_lr = optimizer.param_groups[-1]["lr"]
            logger.info(
                "Epoch[%03d] step[%04d/%04d] loss=%.4f lr=%.2e",
                epoch + 1, batch_idx, num_batches, loss.item(), current_lr,
            )

    return total_loss / num_batches, global_step


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    metrics: SegmentationMetrics,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    """
    Evaluate the model on the validation set.

    Args:
        model:    Segmentation model (eval mode).
        loader:   Validation DataLoader.
        criterion: Loss function.
        metrics:  SegmentationMetrics accumulator (reset internally).
        device:   Target device.
        use_amp:  Whether to use AMP during forward pass.

    Returns:
        (avg_val_loss, mean_iou)
    """
    model.eval()
    metrics.reset()
    total_loss = 0.0

    for batch in loader:
        images: torch.Tensor = batch["image"].to(device, non_blocking=True)
        masks: torch.Tensor = batch["mask"].to(device, non_blocking=True)

        with autocast(enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        metrics.update(preds, masks)

    _, mean_iou = metrics.compute_iou()
    return total_loss / len(loader), mean_iou


# ---------------------------------------------------------------------------
# Checkpoint Utilities
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    mean_iou: float,
    path: Path,
    is_best: bool = False,
) -> None:
    """
    Save a model checkpoint to disk.

    Args:
        model:     The model whose state_dict to save.
        optimizer: The optimiser state_dict to save.
        epoch:     Current epoch index.
        mean_iou:  Validation mIoU at this checkpoint.
        path:      Full file path to write.
        is_best:   If True, log a 🏆 marker.
    """
    state = {
        "epoch": epoch,
        "mean_iou": mean_iou,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(state, path)
    tag = "  ← 🏆 BEST" if is_best else ""
    logger.info("Checkpoint saved → %s (mIoU=%.4f)%s", path, mean_iou, tag)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[int, float]:
    """
    Load a model checkpoint from disk.

    Args:
        path:      Path to the .pth file.
        model:     Model whose state_dict to populate.
        optimizer: If provided, also restore optimiser state.
        device:    Device to map tensors to.

    Returns:
        (start_epoch, best_iou)
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint.get("epoch", 0)
    mean_iou = checkpoint.get("mean_iou", 0.0)
    logger.info("Resumed from %s  (epoch=%d, mIoU=%.4f)", path, epoch, mean_iou)
    return epoch + 1, mean_iou


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments, falling back to config defaults."""
    parser = argparse.ArgumentParser(
        description="Train DeepLabV3+ with Xception backbone",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=CFG.train.num_epochs)
    parser.add_argument("--batch-size", type=int, default=CFG.train.batch_size)
    parser.add_argument("--lr", type=float, default=CFG.train.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=CFG.train.weight_decay)
    parser.add_argument("--output-stride", type=int, default=CFG.model.output_stride,
                        choices=[8, 16])
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable Automatic Mixed Precision")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint .pth to resume from")
    parser.add_argument("--data-root", type=str,
                        default=str(CFG.dataset.data_root))
    parser.add_argument("--seed", type=int, default=CFG.train.seed)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point: orchestrates the full training pipeline."""
    args = parse_args()
    setup_logging(CFG.train.log_dir, CFG.train.log_file)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s | VRAM: %.1f GB",
                    torch.cuda.get_device_name(0),
                    torch.cuda.get_device_properties(0).total_memory / 1e9)

    # --- Model ---
    model = DeepLabV3Plus(
        num_classes=CFG.dataset.num_classes,
        output_stride=args.output_stride,
    ).to(device)
    counts = model.parameter_count()
    logger.info("Model params: %s total, %s trainable",
                f"{counts['total']:,}", f"{counts['trainable']:,}")

    # --- Data ---
    train_loader, val_loader = build_dataloaders(
        data_root=Path(args.data_root)
    )

    # --- Optimiser ---
    param_groups = model.get_param_groups(backbone_lr_multiplier=0.1)
    # Store initial_lr per group for poly-LR reset
    for g in param_groups:
        g["initial_lr"] = g["lr"]
    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=args.weight_decay,
    )

    # --- AMP ---
    use_amp = (not args.no_amp) and (device.type == "cuda")
    scaler = GradScaler(enabled=use_amp)
    if use_amp:
        logger.info("Automatic Mixed Precision: ENABLED")

    # --- Loss ---
    criterion = build_criterion(
        class_weights=CFG.train.class_weights,
        device=device,
    )

    # --- Metrics ---
    metrics = SegmentationMetrics(
        num_classes=CFG.dataset.num_classes,
        ignore_index=CFG.dataset.ignore_index,
        device=device,
    )

    # --- Resume ---
    start_epoch = 0
    best_iou = 0.0
    if args.resume:
        start_epoch, best_iou = load_checkpoint(
            Path(args.resume), model, optimizer, device
        )

    # --- Training Loop ---
    total_steps = args.epochs * len(train_loader)
    global_step = start_epoch * len(train_loader)
    checkpoint_dir = CFG.train.checkpoint_dir

    logger.info(
        "Starting training: epochs=%d, batch=%d, lr=%.2e, AMP=%s",
        args.epochs, args.batch_size, args.lr, use_amp,
    )

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.perf_counter()

        # Backbone freeze warm-up
        if CFG.model.freeze_backbone_epochs > 0:
            if epoch == 0:
                model.freeze_backbone()
                logger.info("Backbone frozen for first %d epochs",
                            CFG.model.freeze_backbone_epochs)
            elif epoch == CFG.model.freeze_backbone_epochs:
                model.unfreeze_backbone()

        # --- Train ---
        train_loss, global_step = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            epoch=epoch,
            global_step=global_step,
            total_steps=total_steps,
            initial_lr=args.lr,
            lr_power=CFG.train.lr_power,
        )

        # --- Validate ---
        val_loss, mean_iou = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            metrics=metrics,
            device=device,
            use_amp=use_amp,
        )

        elapsed = time.perf_counter() - epoch_start
        logger.info(
            "Epoch[%03d/%03d] train_loss=%.4f val_loss=%.4f val_mIoU=%.4f (%.1fs)",
            epoch + 1, args.epochs, train_loss, val_loss, mean_iou, elapsed,
        )

        # --- Save best ---
        is_best = mean_iou > best_iou
        if is_best:
            best_iou = mean_iou
            save_checkpoint(
                model, optimizer, epoch, mean_iou,
                checkpoint_dir / CFG.train.best_model_name,
                is_best=True,
            )

        # --- Periodic backup ---
        if (epoch + 1) % CFG.train.save_every_n_epochs == 0:
            save_checkpoint(
                model, optimizer, epoch, mean_iou,
                checkpoint_dir / f"epoch_{epoch + 1:04d}.pth",
            )

    logger.info("Training complete. Best val mIoU: %.4f", best_iou)


if __name__ == "__main__":
    main()
