# DeepLabV3+ with Xception — Production Semantic Segmentation

> **Key constraint:** Mean inference latency ≤ **49 ms** per image at 512×512.  
> **Primary metric:** Maximum possible mean IoU across 10 classes.

---

## Project Structure

```
DeepLabV3+ with XceptionNN/
├── config.py        ← All hyperparameters, paths, toggles (single source of truth)
├── dataset.py       ← PyTorch Dataset + DataLoader + Albumentations pipeline
├── model.py         ← Xception backbone + ASPP + Decoder (full DeepLabV3+)
├── train.py         ← Training loop (AMP, poly-LR, checkpointing, logging)
├── test.py          ← Inference + latency benchmark + IoU + confusion matrix
├── optimize.py      ← torch.compile / ONNX / TensorRT FP16 export & benchmarks
├── checkpoints/     ← Saved model weights (auto-created)
├── logs/            ← Training and inference logs (auto-created)
└── results/         ← IoU JSON + confusion matrix CSV/PNG (auto-created)
```

---

## 1. Environment Setup

### Requirements

- Python ≥ 3.10  
- PyTorch ≥ 2.0 (for `torch.compile`)  
- NVIDIA GPU strongly recommended for latency constraint  

### Install dependencies

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install albumentations opencv-python-headless numpy matplotlib onnx onnxruntime-gpu
```

> **TensorRT (optional, maximum speed):**
> ```bash
> pip install nvidia-tensorrt pycuda
> ```
> Only available on NVIDIA GPUs. See [TensorRT Install Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/).

---

## 2. Dataset Setup

The pipeline expects a **Pascal VOC-style** layout:

```
data/
├── JPEGImages/               ← RGB images (.jpg or .png)
├── SegmentationClass/        ← Grayscale PNGs (pixel value = class ID, 0–9)
└── ImageSets/
    └── Segmentation/
        ├── train.txt         ← Image stem names, one per line
        └── val.txt
```

### Class mapping (edit `config.py` → `DatasetConfig.class_names` to match your dataset)

| ID | Class       |
|----|-------------|
| 0  | background  |
| 1  | aeroplane   |
| 2  | bicycle     |
| 3  | bird        |
| 4  | boat        |
| 5  | bottle      |
| 6  | bus         |
| 7  | car         |
| 8  | cat         |
| 9  | chair       |

Pixels with value **255** are treated as void/ignore (excluded from loss and metrics).

### Using Pascal VOC 2012

```bash
# Download
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
tar -xf VOCtrainval_11-May-2012.tar

# Move to expected layout
mv VOCdevkit/VOC2012 data/
```

---

## 3. Configuration

All settings live in **`config.py`**. Key knobs:

| Setting | Default | Effect |
|---------|---------|--------|
| `DatasetConfig.image_size` | `(512, 512)` | Reduce to `(384, 384)` if over 49 ms |
| `ModelConfig.output_stride` | `16` | `8` = +IoU, slower; `16` = faster |
| `ModelConfig.backbone_depth` | `"full"` | `"entry"` = skip middle flow, fastest |
| `TrainConfig.use_amp` | `True` | Disable on CPU or old GPUs |
| `TrainConfig.batch_size` | `8` | Reduce if OOM; increase for throughput |
| `InferenceConfig.use_torch_compile` | `True` | `False` if PyTorch < 2.0 |
| `InferenceConfig.use_tensorrt` | `False` | `True` after running `optimize.py --export-trt` |

---

## 4. Training

```bash
# Standard training (uses all config defaults)
python train.py

# Resume from checkpoint
python train.py --resume checkpoints/best_model.pth

# Custom hyperparameters
python train.py --epochs 100 --batch-size 4 --lr 5e-5 --output-stride 16

# Disable AMP (CPU or old GPU)
python train.py --no-amp
```

### What to expect

| Epoch | Expected val mIoU | Notes |
|-------|------------------|-------|
| 10    | ~35–45%          | Decoder learning |
| 30    | ~55–65%          | Full fine-tuning |
| 80    | ~68–76%          | Convergence zone |

Best checkpoint is saved to `checkpoints/best_model.pth` automatically.

---

## 5. Optimization (Hit the 49 ms Target)

Run the optimization pipeline **after** training:

```bash
# Step 1: Baseline benchmark (see where you start)
python optimize.py --checkpoint checkpoints/best_model.pth --profile

# Step 2: Try torch.compile (zero-install, ~1.5× faster)
python optimize.py --checkpoint checkpoints/best_model.pth --compile

# Step 3: Export to ONNX (cross-platform)
python optimize.py --checkpoint checkpoints/best_model.pth --export-onnx

# Step 4: Export TensorRT FP16 engine (NVIDIA only, maximum speed)
python optimize.py --checkpoint checkpoints/best_model.pth --export-trt

# Step 5: Batch-size throughput analysis
python optimize.py --checkpoint checkpoints/best_model.pth --tune-batch
```

### Expected latency by path (RTX 3060, 512×512)

| Method | Approx. Latency | Meets 49 ms? |
|--------|----------------|--------------|
| Eager PyTorch | ~90–120 ms | ❌ |
| torch.compile (reduce-overhead) | ~55–75 ms | ⚠️ borderline |
| ONNX Runtime (GPU) | ~50–65 ms | ⚠️ borderline |
| **TensorRT FP16** | **~25–38 ms** | **✅ Yes** |

> If TensorRT is unavailable, reduce `image_size` to `(384, 384)` and set `backbone_depth = "entry"` in `config.py`. This brings torch.compile into the 49 ms budget on most mid-range GPUs.

---

## 6. Evaluation & Inference

```bash
# Evaluate with PyTorch model
python test.py --checkpoint checkpoints/best_model.pth

# Evaluate with TensorRT engine
python test.py --checkpoint checkpoints/best_model.pth --use-trt

# Reduce image size for faster inference
python test.py --checkpoint checkpoints/best_model.pth --image-size 384 384

# Skip latency benchmark (IoU only)
python test.py --checkpoint checkpoints/best_model.pth --skip-benchmark
```

### Output files

| File | Contents |
|------|----------|
| `results/results.json` | mIoU, per-class IoU, latency stats |
| `results/confusion_matrix.csv` | Row-normalized confusion matrix |
| `results/confusion_matrix.png` | Heatmap visualization |
| `logs/test.log` | Full evaluation log |

---

## 7. Reproducing Results

All randomness is seeded via `set_seed()` in `train.py`. The seed is `42` by default (change in `config.py → TrainConfig.seed`).

To guarantee byte-identical runs, additionally set:
```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```
and set `torch.backends.cudnn.deterministic = True` in `train.py → set_seed()`.

> ⚠️ Deterministic mode reduces training throughput by ~15%. Recommended only for final reproduction runs, not during hyperparameter search.

---

## 8. Architecture Reference

```
Input [B, 3, 512, 512]
    │
    ▼
Xception Entry Flow         → low_level [B, 256, 128, 128]  (stride 4)
    → 16× Middle Flow
    → Exit Flow             → high_level [B, 2048, 32, 32]  (stride 16)
    │
    ▼
ASPP (6, 12, 18 + GAP)     → [B, 256, 32, 32]
    │
    ▼
Decoder (4× upsample + concat low_level → 2× SeparableConv)
    │
    ▼
Classifier (1×1 conv)
    │
    ▼
Bilinear upsample → [B, 10, 512, 512]
```

**Total parameters:** ~41M (full backbone) / ~18M (entry-only backbone)

---

## 9. Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| CUDA OOM during training | Batch size too large | Reduce `batch_size` in config |
| Latency > 49 ms | No TRT / full backbone | Run `optimize.py --export-trt` or reduce `image_size` |
| `FileNotFoundError: train.txt` | Wrong dataset layout | Check `data/ImageSets/Segmentation/train.txt` exists |
| `torch.compile` error | PyTorch < 2.0 | Set `use_torch_compile = False` in config |
| TRT build OOM | Insufficient VRAM | Reduce `trt_workspace_gb` in config |
| Low IoU after 80 epochs | LR too high / data issues | Lower `learning_rate`; check mask class IDs |

---

*Generated by the DeepLabV3+ with XceptionNN pipeline — Staff-Level ML Engineering template.*
