"""
test.py
=======
Inference, latency benchmarking, and metric evaluation for DeepLabV3+ / Xception.

Key constraints enforced here:
  - Latency measured with time.perf_counter() after GPU warmup.
  - Mean latency MUST be ≤ CFG.inference.target_latency_ms (49 ms).
    If it isn't, the script raises RuntimeError with a diagnostic message.
  - Per-class IoU and a confusion matrix are saved to disk.

Usage:
    # Evaluate on val split with best checkpoint
    python test.py --checkpoint checkpoints/best_model.pth

    # Benchmark a TensorRT engine
    python test.py --checkpoint checkpoints/best_model.pth --use-trt

    # Override image resolution
    python test.py --checkpoint checkpoints/best_model.pth --image-size 384 384
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import CFG
from dataset import SegmentationDataset, build_val_transforms
from model import DeepLabV3Plus
from train import SegmentationMetrics, load_checkpoint, setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Latency Benchmark
# ---------------------------------------------------------------------------

class LatencyBenchmark:
    """
    Measures per-image GPU inference latency using time.perf_counter().

    Strategy:
      1. Run `warmup_runs` forward passes to heat up GPU caches / JIT kernels.
      2. Synchronize GPU before and after each timed pass (cuda.synchronize).
      3. Report mean, p50, p95, and max latency in milliseconds.

    This is the correct approach for GPU latency measurement.  A common mistake
    is to omit cuda.synchronize(), which makes GPU kernels appear to complete
    instantaneously because they are launched asynchronously.

    Args:
        warmup_runs:    Number of un-timed passes (default: CFG.inference.warmup_runs).
        benchmark_runs: Number of timed passes (default: CFG.inference.benchmark_runs).
        target_ms:      Hard ceiling; RuntimeError raised if mean exceeds this.
    """

    def __init__(
        self,
        warmup_runs: int = CFG.inference.warmup_runs,
        benchmark_runs: int = CFG.inference.benchmark_runs,
        target_ms: float = CFG.inference.target_latency_ms,
    ) -> None:
        self.warmup_runs = warmup_runs
        self.benchmark_runs = benchmark_runs
        self.target_ms = target_ms

    @torch.no_grad()
    def run(
        self,
        model: torch.nn.Module,
        dummy_input: torch.Tensor,
        device: torch.device,
    ) -> dict:
        """
        Execute the benchmark and return a statistics dict.

        Args:
            model:       Eval-mode model to benchmark.
            dummy_input: Representative input tensor [1, 3, H, W].
            device:      Target device.

        Returns:
            Dict with keys: mean_ms, median_ms, p95_ms, max_ms, all_ms.

        Raises:
            RuntimeError: If mean_ms > target_ms.
        """
        dummy_input = dummy_input.to(device)
        use_cuda = device.type == "cuda"

        # --- Warmup ---
        logger.info("Running %d warmup passes...", self.warmup_runs)
        for _ in range(self.warmup_runs):
            _ = model(dummy_input)
        if use_cuda:
            torch.cuda.synchronize()

        # --- Timed runs ---
        latencies_ms: List[float] = []
        logger.info("Benchmarking %d passes...", self.benchmark_runs)
        for _ in range(self.benchmark_runs):
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(dummy_input)
            if use_cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        arr = np.array(latencies_ms)
        stats = {
            "mean_ms":   float(np.mean(arr)),
            "median_ms": float(np.median(arr)),
            "p95_ms":    float(np.percentile(arr, 95)),
            "max_ms":    float(np.max(arr)),
            "all_ms":    latencies_ms,
        }

        logger.info(
            "Latency — mean: %.2f ms | p50: %.2f ms | p95: %.2f ms | max: %.2f ms",
            stats["mean_ms"], stats["median_ms"], stats["p95_ms"], stats["max_ms"],
        )

        if stats["mean_ms"] > self.target_ms:
            raise RuntimeError(
                f"LATENCY CONSTRAINT VIOLATED: mean={stats['mean_ms']:.2f} ms "
                f"> target={self.target_ms:.1f} ms.\n"
                "Remediation options:\n"
                "  1. Run optimize.py to export a TensorRT FP16 engine.\n"
                "  2. Reduce --image-size (e.g., 384 384).\n"
                "  3. Switch backbone_depth to 'entry' in config.py.\n"
                "  4. Enable torch.compile: CFG.inference.use_torch_compile = True."
            )

        logger.info(
            "✅ Latency constraint SATISFIED: %.2f ms ≤ %.1f ms",
            stats["mean_ms"], self.target_ms,
        )
        return stats


# ---------------------------------------------------------------------------
# IoU Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_iou(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = CFG.dataset.num_classes,
    ignore_index: int = CFG.dataset.ignore_index,
) -> Tuple[List[float], float, np.ndarray]:
    """
    Compute per-class IoU and a normalized confusion matrix over the full val set.

    Args:
        model:        Eval-mode segmentation model.
        loader:       Validation DataLoader (batch_size=1 recommended).
        device:       Target device.
        num_classes:  Number of segmentation classes.
        ignore_index: Void pixel class ID.

    Returns:
        per_class_iou: List of per-class IoU values [num_classes].
        mean_iou:      Scalar mIoU.
        conf_matrix:   Row-normalized confusion matrix [num_classes, num_classes].
    """
    model.eval()
    metrics = SegmentationMetrics(
        num_classes=num_classes,
        ignore_index=ignore_index,
        device=device,
    )

    for batch in loader:
        images: torch.Tensor = batch["image"].to(device, non_blocking=True)
        masks: torch.Tensor = batch["mask"].to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1)
        metrics.update(preds, masks)

    per_class_iou, mean_iou = metrics.compute_iou()

    # Row-normalise confusion matrix for plotting
    cm = metrics.confusion_matrix.float().cpu().numpy()
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    conf_matrix_norm = cm / row_sums

    return per_class_iou.cpu().tolist(), mean_iou, conf_matrix_norm


# ---------------------------------------------------------------------------
# Confusion Matrix Visualisation (text fallback + optional matplotlib)
# ---------------------------------------------------------------------------

def save_confusion_matrix(
    conf_matrix: np.ndarray,
    class_names: Tuple[str, ...],
    output_path: Path,
) -> None:
    """
    Save a normalized confusion matrix as both a CSV and a PNG heatmap.

    The PNG requires matplotlib; if unavailable, only the CSV is written.

    Args:
        conf_matrix:  Normalized confusion matrix [C, C].
        class_names:  Sequence of class name strings.
        output_path:  Base path (extension ignored; .csv and .png are appended).
    """
    # Always save as CSV (no extra deps)
    csv_path = output_path.with_suffix(".csv")
    header = ",".join(class_names)
    np.savetxt(csv_path, conf_matrix, delimiter=",", header=header,
               comments="", fmt="%.4f")
    logger.info("Confusion matrix saved → %s", csv_path)

    # Attempt matplotlib heatmap
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(conf_matrix, interpolation="nearest", cmap="Blues",
                       vmin=0.0, vmax=1.0)
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Normalized Confusion Matrix")

        for i in range(len(class_names)):
            for j in range(len(class_names)):
                color = "white" if conf_matrix[i, j] > 0.5 else "black"
                ax.text(j, i, f"{conf_matrix[i, j]:.2f}",
                        ha="center", va="center", fontsize=6, color=color)

        png_path = output_path.with_suffix(".png")
        plt.tight_layout()
        plt.savefig(png_path, dpi=150)
        plt.close()
        logger.info("Confusion matrix heatmap saved → %s", png_path)
    except ImportError:
        logger.warning("matplotlib not installed — PNG confusion matrix skipped.")


# ---------------------------------------------------------------------------
# TensorRT Inference Wrapper
# ---------------------------------------------------------------------------

def load_trt_engine(engine_path: Path):
    """
    Load a TensorRT engine and return a callable inference function.

    Requires: tensorrt, pycuda — install with:
        pip install nvidia-tensorrt pycuda

    Args:
        engine_path: Path to the .trt serialized engine file.

    Returns:
        A callable f(input_tensor) → output_tensor.

    Raises:
        ImportError: If tensorrt or pycuda are not installed.
        FileNotFoundError: If engine_path does not exist.
    """
    try:
        import tensorrt as trt
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda
    except ImportError as exc:
        raise ImportError(
            "TensorRT inference requires 'tensorrt' and 'pycuda'.\n"
            "Install: pip install nvidia-tensorrt pycuda"
        ) from exc

    if not engine_path.exists():
        raise FileNotFoundError(
            f"TRT engine not found: {engine_path}\n"
            "Run: python optimize.py --export-trt"
        )

    logger.info("Loading TRT engine from %s", engine_path)
    trt_logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(trt_logger)

    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()

    def infer(x: torch.Tensor) -> torch.Tensor:
        """Run one forward pass through the TRT engine."""
        assert x.is_cuda, "Input must be a CUDA tensor for TRT inference."
        output_shape = (
            x.shape[0],
            CFG.dataset.num_classes,
            *CFG.dataset.image_size,
        )
        output = torch.empty(output_shape, dtype=torch.float32, device=x.device)
        bindings = [x.data_ptr(), output.data_ptr()]
        context.execute_v2(bindings=bindings)
        return output

    return infer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the test script."""
    parser = argparse.ArgumentParser(
        description="Evaluate DeepLabV3+ with latency benchmarking and IoU metrics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", type=str,
        default=str(CFG.train.checkpoint_dir / CFG.train.best_model_name),
        help="Path to the model .pth checkpoint",
    )
    parser.add_argument(
        "--data-root", type=str, default=str(CFG.dataset.data_root),
    )
    parser.add_argument(
        "--image-size", type=int, nargs=2, default=list(CFG.dataset.image_size),
        metavar=("H", "W"),
        help="Override inference resolution (reduces latency at cost of accuracy)",
    )
    parser.add_argument(
        "--output-stride", type=int, default=CFG.model.output_stride, choices=[8, 16],
    )
    parser.add_argument(
        "--use-trt", action="store_true",
        help="Run inference with TensorRT engine (requires optimize.py first)",
    )
    parser.add_argument(
        "--skip-benchmark", action="store_true",
        help="Skip latency benchmark (IoU evaluation only)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Directory to write IoU JSON and confusion matrix",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point: load model → benchmark latency → evaluate IoU → save results."""
    args = parse_args()
    setup_logging(CFG.train.log_dir, "test.log")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_size: Tuple[int, int] = tuple(args.image_size)  # type: ignore[assignment]

    # -----------------------------------------------------------------------
    # Load model
    # -----------------------------------------------------------------------
    model = DeepLabV3Plus(
        num_classes=CFG.dataset.num_classes,
        output_stride=args.output_stride,
    ).to(device)

    load_checkpoint(Path(args.checkpoint), model, device=device)
    model.eval()

    # Optional: torch.compile for PyTorch 2.x speed boost
    if CFG.inference.use_torch_compile and not args.use_trt:
        try:
            logger.info("Applying torch.compile (mode=%s)…", CFG.inference.torch_compile_mode)
            model = torch.compile(model, mode=CFG.inference.torch_compile_mode)
        except Exception as exc:  # noqa: BLE001
            logger.warning("torch.compile failed (%s) — falling back to eager mode.", exc)

    # -----------------------------------------------------------------------
    # TensorRT wrapper (optional)
    # -----------------------------------------------------------------------
    if args.use_trt:
        infer_fn = load_trt_engine(CFG.inference.trt_engine_path)
        logger.info("Using TensorRT engine for inference.")
    else:
        infer_fn = model  # standard PyTorch call

    # -----------------------------------------------------------------------
    # Latency benchmark
    # -----------------------------------------------------------------------
    latency_stats: Optional[dict] = None
    if not args.skip_benchmark:
        dummy = torch.randn(1, 3, *image_size)
        benchmark = LatencyBenchmark(
            warmup_runs=CFG.inference.warmup_runs,
            benchmark_runs=CFG.inference.benchmark_runs,
            target_ms=CFG.inference.target_latency_ms,
        )
        try:
            latency_stats = benchmark.run(infer_fn, dummy, device)
        except RuntimeError as err:
            logger.error(str(err))
            logger.error(
                "Consider running: python optimize.py --export-trt  "
                "to produce a TensorRT FP16 engine."
            )
            sys.exit(1)
    else:
        logger.info("Latency benchmark skipped (--skip-benchmark).")

    # -----------------------------------------------------------------------
    # IoU evaluation
    # -----------------------------------------------------------------------
    logger.info("Starting IoU evaluation on validation set…")
    val_ds = SegmentationDataset(
        data_root=Path(args.data_root),
        split=CFG.dataset.val_split,
        transforms=build_val_transforms(image_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=CFG.train.num_workers,
        pin_memory=CFG.train.pin_memory,
    )

    per_class_iou, mean_iou, conf_matrix = evaluate_iou(
        model=model,
        loader=val_loader,
        device=device,
    )

    # Log per-class results
    logger.info("─" * 52)
    logger.info("%-20s  %s", "Class", "IoU")
    logger.info("─" * 52)
    for cls_name, iou in zip(CFG.dataset.class_names, per_class_iou):
        logger.info("%-20s  %.4f", cls_name, iou)
    logger.info("─" * 52)
    logger.info("%-20s  %.4f  ← TARGET: maximize", "Mean IoU", mean_iou)
    logger.info("─" * 52)

    # -----------------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------------
    results: dict = {
        "mean_iou": mean_iou,
        "per_class_iou": dict(zip(CFG.dataset.class_names, per_class_iou)),
        "latency": latency_stats,
    }
    json_path = output_dir / "results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    logger.info("Results saved → %s", json_path)

    save_confusion_matrix(
        conf_matrix=conf_matrix,
        class_names=CFG.dataset.class_names,
        output_path=output_dir / "confusion_matrix",
    )

    # Final summary line for CI/CD pipelines to grep
    logger.info(
        "FINAL | mIoU=%.4f | latency_mean=%.2fms | constraint=%s",
        mean_iou,
        latency_stats["mean_ms"] if latency_stats else float("nan"),
        "PASS" if latency_stats else "SKIPPED",
    )


if __name__ == "__main__":
    main()
