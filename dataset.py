"""
dataset.py
==========
PyTorch Dataset and DataLoader for the DeepLabV3+ / Xception segmentation pipeline.

Expected on-disk layout (Pascal VOC style):
    <data_root>/
        JPEGImages/           ← RGB images  (*.jpg | *.png)
        SegmentationClass/    ← Palette-indexed PNGs (pixel value == class id)
        ImageSets/
            Segmentation/
                train.txt     ← newline-separated image stem names
                val.txt

Class IDs in the mask must be in [0, num_classes-1].
Pixels labelled CFG.dataset.ignore_index (255) are excluded from loss & metrics.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from config import CFG

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Augmentation Pipelines
# ---------------------------------------------------------------------------

def build_train_transforms(image_size: Tuple[int, int]) -> A.Compose:
    """
    Build the training augmentation pipeline.

    Strategy:
      - Geometric: random scale + crop to enforce invariance to scale/position.
      - Color: hue/saturation/brightness shifts for lighting robustness.
      - Normalization: ImageNet mean/std (backbone was pre-trained on ImageNet).

    Args:
        image_size: Target (height, width) fed to the model.

    Returns:
        An albumentations Compose pipeline.
    """
    h, w = image_size
    return A.Compose(
        [
            # 1. Scale jitter before crop — simulates multi-scale training
            A.LongestMaxSize(max_size=int(max(h, w) * 1.5)),
            A.PadIfNeeded(min_height=h, min_width=w,
                          border_mode=cv2.BORDER_CONSTANT,
                          value=0, mask_value=CFG.dataset.ignore_index),
            A.RandomCrop(height=h, width=w),

            # 2. Flips
            A.HorizontalFlip(p=0.5),

            # 3. Colour augmentation (image only, mask untouched automatically)
            A.OneOf(
                [
                    A.ColorJitter(brightness=0.4, contrast=0.4,
                                  saturation=0.4, hue=0.1, p=1.0),
                    A.RandomBrightnessContrast(brightness_limit=0.3,
                                               contrast_limit=0.3, p=1.0),
                ],
                p=0.8,
            ),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20,
                                 val_shift_limit=15, p=0.3),

            # 4. Mild blur to reduce high-frequency artefact sensitivity
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),

            # 5. Normalise & convert to tensor
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def build_val_transforms(image_size: Tuple[int, int]) -> A.Compose:
    """
    Build the deterministic validation / inference transform.

    No stochastic augmentation — only resize + normalize.

    Args:
        image_size: Target (height, width).

    Returns:
        An albumentations Compose pipeline.
    """
    h, w = image_size
    return A.Compose(
        [
            A.Resize(height=h, width=w, interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SegmentationDataset(Dataset):
    """
    Pascal VOC–style segmentation dataset.

    Gracefully skips corrupted image/mask pairs and logs a warning so that
    a single bad file does not crash an entire training run.

    Args:
        data_root:    Root directory (see module docstring for layout).
        split:        "train" or "val".
        transforms:   An albumentations Compose pipeline.
        num_classes:  Number of valid class IDs (used for range validation).
        ignore_index: Mask pixel value to exclude from loss/metrics.
    """

    def __init__(
        self,
        data_root: Path,
        split: str,
        transforms: A.Compose,
        num_classes: int = CFG.dataset.num_classes,
        ignore_index: int = CFG.dataset.ignore_index,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.transforms = transforms
        self.num_classes = num_classes
        self.ignore_index = ignore_index

        self.image_dir = self.data_root / "JPEGImages"
        self.mask_dir = self.data_root / "SegmentationClass"
        self.split_file = (
            self.data_root / "ImageSets" / "Segmentation" / f"{split}.txt"
        )

        self.stems: List[str] = self._load_split_file()
        logger.info(
            "Dataset[%s] loaded: %d samples from %s",
            split,
            len(self.stems),
            self.data_root,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_split_file(self) -> List[str]:
        """Read stem names from the split .txt file, stripping blank lines."""
        if not self.split_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {self.split_file}\n"
                "Expected layout: <data_root>/ImageSets/Segmentation/<split>.txt"
            )
        with open(self.split_file, "r", encoding="utf-8") as fh:
            stems = [line.strip() for line in fh if line.strip()]
        if not stems:
            raise ValueError(f"Split file is empty: {self.split_file}")
        return stems

    def _find_image_path(self, stem: str) -> Optional[Path]:
        """Try common image extensions and return the first that exists."""
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            p = self.image_dir / f"{stem}{ext}"
            if p.exists():
                return p
        return None

    def _load_image(self, path: Path) -> Optional[np.ndarray]:
        """Load an RGB image; return None on failure."""
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            logger.warning("Corrupted or unreadable image: %s — skipping", path)
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _load_mask(self, stem: str) -> Optional[np.ndarray]:
        """Load a palette-indexed mask PNG; return None on failure."""
        mask_path = self.mask_dir / f"{stem}.png"
        if not mask_path.exists():
            logger.warning("Mask not found: %s — skipping", mask_path)
            return None
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            logger.warning("Corrupted mask: %s — skipping", mask_path)
            return None
        return mask.astype(np.int64)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Return a dict with keys:
          "image"  → FloatTensor [3, H, W]  (ImageNet-normalised)
          "mask"   → LongTensor  [H, W]     (class IDs; ignore_index for void)

        Corrupted files return a zero-filled placeholder so the DataLoader
        never crashes mid-epoch.  The loss function's ignore_index handles the
        placeholder mask silently.
        """
        stem = self.stems[idx]
        img_path = self._find_image_path(stem)

        # --- Safe loading ---
        if img_path is None:
            logger.warning("Image not found for stem '%s' — returning placeholder", stem)
            return self._placeholder()

        image = self._load_image(img_path)
        mask = self._load_mask(stem)

        if image is None or mask is None:
            return self._placeholder()

        # --- Transforms ---
        try:
            result = self.transforms(image=image, mask=mask)
            image_t: torch.Tensor = result["image"]       # [3, H, W] float32
            mask_t: torch.Tensor = result["mask"].long()  # [H, W]    int64
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Transform failed for stem '%s': %s — returning placeholder", stem, exc
            )
            return self._placeholder()

        return {"image": image_t, "mask": mask_t}

    def _placeholder(self) -> Dict[str, torch.Tensor]:
        """Return a zero-filled sample (all mask pixels → ignore_index)."""
        h, w = CFG.dataset.image_size
        image = torch.zeros(3, h, w, dtype=torch.float32)
        mask = torch.full((h, w), self.ignore_index, dtype=torch.long)
        return {"image": image, "mask": mask}


# ---------------------------------------------------------------------------
# DataLoader Factory
# ---------------------------------------------------------------------------

def build_dataloaders(
    data_root: Optional[Path] = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Construct train and validation DataLoaders from config.

    Args:
        data_root: Override CFG.dataset.data_root (useful in tests).

    Returns:
        (train_loader, val_loader)
    """
    root = Path(data_root) if data_root else CFG.dataset.data_root
    size = CFG.dataset.image_size

    train_ds = SegmentationDataset(
        data_root=root,
        split=CFG.dataset.train_split,
        transforms=build_train_transforms(size),
    )
    val_ds = SegmentationDataset(
        data_root=root,
        split=CFG.dataset.val_split,
        transforms=build_val_transforms(size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=CFG.train.batch_size,
        shuffle=True,
        num_workers=CFG.train.num_workers,
        pin_memory=CFG.train.pin_memory,
        drop_last=True,   # keeps batch size uniform; avoids BN instability
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,     # always validate one image at a time for fair IoU
        shuffle=False,
        num_workers=CFG.train.num_workers,
        pin_memory=CFG.train.pin_memory,
        drop_last=False,
    )

    logger.info(
        "DataLoaders ready — train: %d batches | val: %d samples",
        len(train_loader),
        len(val_ds),
    )
    return train_loader, val_loader
