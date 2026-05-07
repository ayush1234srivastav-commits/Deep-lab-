"""
optimize.py
===========
Speed-optimization pipeline for DeepLabV3+ / Xception.

Provides three optimization paths, selectable via CLI flags:

  Path A — torch.compile  (PyTorch 2.x, zero-install)
    Compiles the model graph with TorchDynamo + TorchInductor.
    Typically achieves 1.3–1.8× speedup on modern GPUs.
    Use when TensorRT is unavailable.

  Path B — ONNX export  (cross-runtime)
    Exports to ONNX for deployment on ONNX Runtime, OpenVINO, TensorRT.
    Requires: pip install onnx onnxruntime-gpu

  Path C — TensorRT FP16  (NVIDIA GPU only, maximum performance)
    Converts ONNX → TensorRT engine with FP16 precision.
    Expected latency: 15–35 ms for DeepLabV3+ at 512×512 on a modern GPU.
    Requires: pip install nvidia-tensorrt pycuda

Tradeoff note:
  TensorRT FP16 is the only reliable path to hit ≤ 49 ms for this architecture
  at full 512×512 resolution on mid-range NVIDIA hardware (RTX 3060-class).
  On high-end GPUs (A100, RTX 4090), torch.compile may  already satisfy the budget.
  On CPU-only machines, reduce image_size to 384×384 and use ONNX Runtime.

Usage:
    # Check latency of vanilla PyTorch model
    python optimize.py --checkpoint checkpoints/best_model.pth --profile

    # Export to ONNX
    python optimize.py --checkpoint checkpoints/best_model.pth --export-onnx

    # Export ONNX → TensorRT FP16 engine
    python optimize.py --checkpoint checkpoints/best_model.pth --export-trt

    # Test torch.compile speedup
    python optimize.py --checkpoint checkpoints/best_model.pth --compile
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import CFG
from model import DeepLabV3Plus
from train import load_checkpoint, setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility: timed benchmark
# ---------------------------------------------------------------------------

def _benchmark(
    fn: Callable[[torch.Tensor], torch.Tensor],
    dummy: torch.Tensor,
    device: torch.device,
    warmup: int = CFG.inference.warmup_runs,
    runs: int = CFG.inference.benchmark_runs,
    label: str = "model",
) -> float:
    """
    Warm up then time `fn(dummy)` for `runs` iterations.

    Args:
        fn:     Callable that accepts a CUDA/CPU tensor and returns a tensor.
        dummy:  Representative input tensor.
        device: Device (used to decide whether to call cuda.synchronize).
        warmup: Number of un-timed passes.
        runs:   Number of timed passes.
        label:  String printed in log messages.

    Returns:
        Mean latency in milliseconds.
    """
    use_cuda = device.type == "cuda"
    dummy = dummy.to(device)

    with torch.no_grad():
        for _ in range(warmup):
            fn(dummy)
        if use_cuda:
            torch.cuda.synchronize()

        latencies: List[float] = []
        for _ in range(runs):
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(dummy)
            if use_cuda:
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    logger.info(
        "[%s] mean=%.2f ms | p95=%.2f ms | target=%.1f ms | %s",
        label, mean_ms, p95_ms,
        CFG.inference.target_latency_ms,
        "✅ PASS" if mean_ms <= CFG.inference.target_latency_ms else "❌ FAIL",
    )
    return mean_ms


# ---------------------------------------------------------------------------
# Path A: torch.compile
# ---------------------------------------------------------------------------

def run_torch_compile(
    model: nn.Module,
    dummy: torch.Tensor,
    device: torch.device,
    mode: str = CFG.inference.torch_compile_mode,
) -> None:
    """
    Compile the model with torch.compile and benchmark both eager and compiled.

    Args:
        model:  Eval-mode PyTorch model.
        dummy:  Dummy input tensor [1, 3, H, W].
        device: Target device.
        mode:   Compilation mode ("reduce-overhead" recommended for latency).
    """
    logger.info("─── torch.compile benchmark (mode=%s) ───", mode)

    # Baseline eager
    _benchmark(model, dummy, device, label="eager")

    # Compiled
    try:
        compiled = torch.compile(model, mode=mode)
        _benchmark(compiled, dummy, device, label=f"compiled[{mode}]")
    except Exception as exc:  # noqa: BLE001
        logger.error("torch.compile failed: %s", exc)
        logger.info("Requires PyTorch ≥ 2.0. Upgrade with: pip install torch --upgrade")


# ---------------------------------------------------------------------------
# Path B: ONNX export
# ---------------------------------------------------------------------------

def export_onnx(
    model: nn.Module,
    dummy: torch.Tensor,
    output_path: Path,
    opset: int = CFG.inference.onnx_opset,
) -> Path:
    """
    Export the model to ONNX format.

    Dynamic batch axes are registered so the engine accepts any batch size
    at runtime (useful for batch-size tuning experiments).

    Args:
        model:       Eval-mode PyTorch model.
        dummy:       Dummy input tensor [1, 3, H, W].
        output_path: Destination .onnx file path.
        opset:       ONNX opset version (17 recommended for modern ops).

    Returns:
        The output_path on success.

    Raises:
        ImportError: If the `onnx` package is not installed.
    """
    try:
        import onnx
    except ImportError as exc:
        raise ImportError("Install onnx: pip install onnx") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Exporting ONNX model to %s (opset=%d)…", output_path, opset)

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(output_path),
            opset_version=opset,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={
                "image":  {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
            do_constant_folding=True,
        )

    # Verify the exported graph
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX model verified ✅  → %s", output_path)
    return output_path


def benchmark_onnx(onnx_path: Path, dummy: torch.Tensor, device: torch.device) -> float:
    """
    Benchmark an ONNX model with ONNX Runtime and return mean latency.

    Args:
        onnx_path: Path to the .onnx file.
        dummy:     CPU numpy-compatible dummy input.
        device:    Used only for naming in log messages.

    Returns:
        Mean latency in milliseconds.
    """
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("Install onnxruntime-gpu: pip install onnxruntime-gpu") from exc

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
        if device.type == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = sess.get_inputs()[0].name
    dummy_np = dummy.cpu().numpy()

    def _ort_infer(x: torch.Tensor) -> None:
        sess.run(None, {input_name: dummy_np})

    return _benchmark(
        lambda x: _ort_infer(x),
        dummy,
        device=torch.device("cpu"),   # ORT manages its own device
        label="onnxruntime",
    )


# ---------------------------------------------------------------------------
# Path C: TensorRT FP16
# ---------------------------------------------------------------------------

def export_trt(
    onnx_path: Path,
    engine_path: Path,
    fp16: bool = CFG.inference.trt_fp16,
    workspace_gb: int = CFG.inference.trt_workspace_gb,
    image_size: Tuple[int, int] = CFG.dataset.image_size,
) -> Path:
    """
    Convert an ONNX model to a TensorRT FP16 engine.

    FP16 mode halves memory bandwidth pressure and enables Tensor Core
    acceleration on Ampere/Turing/Hopper GPUs.  This is the primary tool
    for breaking the 49 ms barrier with DeepLabV3+ at 512×512.

    Expected latency after TRT FP16 on RTX 3060:  ~25–35 ms.
    Expected latency after TRT FP16 on RTX 4090:  ~8–14 ms.

    Args:
        onnx_path:   Path to the .onnx model.
        engine_path: Destination .trt file.
        fp16:        Enable FP16 precision (recommended).
        workspace_gb: Max GPU memory (GB) TRT may use during optimization.
        image_size:  (H, W) used to set explicit optimization profile.

    Returns:
        engine_path on success.

    Raises:
        ImportError: If tensorrt is not installed.
        FileNotFoundError: If onnx_path does not exist.
    """
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise ImportError(
            "Install TensorRT: pip install nvidia-tensorrt\n"
            "See: https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html"
        ) from exc

    if not onnx_path.exists():
        raise FileNotFoundError(
            f"ONNX model not found: {onnx_path}\n"
            "Run first: python optimize.py --export-onnx"
        )

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = image_size
    trt_logger = trt.Logger(trt.Logger.INFO)

    logger.info("Building TRT engine from %s (fp16=%s)…", onnx_path, fp16)

    builder = trt.Builder(trt_logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, trt_logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error("TRT parser error: %s", parser.get_error(i))
            raise RuntimeError("Failed to parse ONNX model in TensorRT.")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30)
    )

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("FP16 precision enabled.")
    else:
        logger.warning("FP16 not supported on this GPU — using FP32.")

    # Optimization profile: min=1, opt=1, max=8 for batch-size flexibility
    profile = builder.create_optimization_profile()
    profile.set_shape("image",
                      min=(1, 3, h, w),
                      opt=(1, 3, h, w),
                      max=(8, 3, h, w))
    config.add_optimization_profile(profile)

    logger.info("Compiling TRT engine… (this may take several minutes)")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed.")

    with open(engine_path, "wb") as f:
        f.write(serialized_engine)

    logger.info("TRT engine saved → %s", engine_path)
    return engine_path


def benchmark_trt(engine_path: Path, device: torch.device,
                   image_size: Tuple[int, int] = CFG.dataset.image_size) -> float:
    """
    Load and benchmark a TensorRT engine.

    Args:
        engine_path: Path to the serialized .trt engine.
        device:      Must be a CUDA device.
        image_size:  (H, W) of the test input.

    Returns:
        Mean latency in milliseconds.
    """
    from test import load_trt_engine
    infer_fn = load_trt_engine(engine_path)
    dummy = torch.randn(1, 3, *image_size, device=device)
    return _benchmark(infer_fn, dummy, device, label="tensorrt")


# ---------------------------------------------------------------------------
# Batch-Size Tuner
# ---------------------------------------------------------------------------

def tune_batch_size(
    model: nn.Module,
    device: torch.device,
    image_size: Tuple[int, int] = CFG.dataset.image_size,
    max_batch: int = 16,
) -> None:
    """
    Sweep batch sizes 1–max_batch and report throughput vs latency.

    This informs the optimal batch size for server-side streaming inference
    where you want maximum images/second while each image still hits ≤49 ms.

    Note: Real-time single-image latency is always measured at batch_size=1.
    Larger batches increase throughput but NOT per-image wall-clock latency
    (since images wait in a queue).

    Args:
        model:      Eval-mode model.
        device:     CUDA device.
        image_size: (H, W).
        max_batch:  Maximum batch size to test.
    """
    logger.info("═══ Batch-Size Tuning Sweep ═══")
    logger.info("%-12s %-16s %-20s", "BatchSize", "Mean Latency(ms)", "Throughput(img/s)")
    logger.info("─" * 52)

    for bs in [1, 2, 4, 8, 16][:max_batch]:
        dummy = torch.randn(bs, 3, *image_size, device=device)
        try:
            mean_ms = _benchmark(model, dummy, device,
                                  warmup=5, runs=30,
                                  label=f"bs={bs}")
            throughput = bs / (mean_ms / 1000.0)
            marker = " ← use for streaming" if throughput == max else ""
            logger.info("%-12d %-16.2f %-20.1f%s", bs, mean_ms, throughput, marker)
        except RuntimeError as exc:
            logger.warning("OOM at batch_size=%d: %s", bs, exc)
            break


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse optimization CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Optimize DeepLabV3+ for ≤49 ms inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str,
                        default=str(CFG.train.checkpoint_dir / CFG.train.best_model_name))
    parser.add_argument("--output-stride", type=int, default=CFG.model.output_stride,
                        choices=[8, 16])
    parser.add_argument("--image-size", type=int, nargs=2,
                        default=list(CFG.dataset.image_size), metavar=("H", "W"))

    # Actions (at least one required)
    parser.add_argument("--profile",     action="store_true", help="Benchmark eager PyTorch")
    parser.add_argument("--compile",     action="store_true", help="Benchmark torch.compile")
    parser.add_argument("--export-onnx", action="store_true", help="Export ONNX model")
    parser.add_argument("--export-trt",  action="store_true", help="Export TensorRT engine")
    parser.add_argument("--bench-trt",   action="store_true", help="Benchmark TRT engine")
    parser.add_argument("--tune-batch",  action="store_true", help="Batch-size sweep")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point: run the requested optimization steps."""
    args = parse_args()
    setup_logging(CFG.train.log_dir, "optimize.log")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    if device.type == "cpu":
        logger.warning(
            "No CUDA GPU detected. TensorRT paths are unavailable. "
            "ONNX Runtime (CPU) and torch.compile will still work."
        )

    image_size: Tuple[int, int] = tuple(args.image_size)  # type: ignore
    dummy = torch.randn(1, 3, *image_size)

    # Load model
    model = DeepLabV3Plus(
        num_classes=CFG.dataset.num_classes,
        output_stride=args.output_stride,
    ).to(device)
    load_checkpoint(Path(args.checkpoint), model, device=device)
    model.eval()

    if args.profile:
        logger.info("─── Eager PyTorch profile ───")
        _benchmark(model, dummy, device, label="eager-pytorch")

    if args.compile:
        run_torch_compile(model, dummy, device)

    if args.export_onnx or args.export_trt:
        onnx_path = export_onnx(model, dummy.cpu(), CFG.inference.onnx_model_path)
        _benchmark_onnx = benchmark_onnx(onnx_path, dummy, device)

    if args.export_trt:
        trt_path = export_trt(
            onnx_path=CFG.inference.onnx_model_path,
            engine_path=CFG.inference.trt_engine_path,
            image_size=image_size,
        )
        benchmark_trt(trt_path, device, image_size)

    if args.bench_trt:
        benchmark_trt(CFG.inference.trt_engine_path, device, image_size)

    if args.tune_batch:
        tune_batch_size(model, device, image_size)

    if not any([args.profile, args.compile, args.export_onnx,
                args.export_trt, args.bench_trt, args.tune_batch]):
        logger.warning("No action specified. Run with --help to see options.")


if __name__ == "__main__":
    main()
