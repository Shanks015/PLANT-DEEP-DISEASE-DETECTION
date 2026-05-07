# Deep Plant Disease Detection

A research-grade deep learning system for **plant leaf disease classification**, **lesion segmentation**, **severity estimation**, and **cross-domain benchmarking** — optimized for NVIDIA RTX 3050 laptop GPU.

## 🎯 Features

| Component | Description |
|-----------|-------------|
| **Classification** | 38-class disease classification using CNN / ViT / Hybrid backbones |
| **Segmentation** | U-Net encoder-decoder for leaf/lesion region segmentation |
| **Severity Estimation** | Regression (0–1) or 3-class (low/medium/high) severity scoring |
| **Domain Adaptation** | DANN (gradient reversal) for PlantVillage → PlantDoc transfer |
| **Hybrid Architecture** | Lightweight CNN-Transformer (<5M params, <1 GFLOP) |
| **Explainability** | Grad-CAM visualization of model attention |
| **Edge Deployment** | ONNX export with quantization support |

## 📁 Project Structure

```
├── configs/                    # Experiment YAML configurations
│   ├── default.yaml            # Base config with all keys
│   ├── baseline.yaml           # PlantVillage-only baseline
│   ├── segmentation.yaml       # Segmentation + classification
│   ├── domain_adaptation.yaml  # DANN cross-domain
│   └── hybrid.yaml             # Full CNN-Transformer hybrid
├── src/                        # Source code
│   ├── config.py               # Config loader (YAML + CLI)
│   ├── datasets/               # Dataset loaders + transforms
│   ├── models/                 # All model architectures
│   ├── training/               # Training loop, losses, schedulers
│   ├── evaluation/             # Metrics, Grad-CAM, profiler
│   └── utils/                  # Checkpoints, logging, seed
├── scripts/                    # Entry-point scripts
│   ├── train.py                # Main training script
│   ├── evaluate.py             # Evaluation + visualization
│   ├── prepare_data.py         # Dataset splitting
│   ├── export_onnx.py          # ONNX export
│   ├── ablation.py             # Ablation study runner
│   └── demo_inference.py       # Single-image demo
├── data/                       # Datasets (gitignored)
├── checkpoints/                # Saved models
├── logs/                       # TensorBoard logs
└── notebooks/                  # Analysis notebooks
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Download datasets and place raw images:
- **PlantVillage**: [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) → `data/raw/plantvillage/`
- **PlantDoc**: [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset) → `data/raw/plantdoc/`

Then split into train/val/test:
```bash
python scripts/prepare_data.py --dataset all
```

### 3. Train a Model

```bash
# Baseline (ResNet-18 on PlantVillage)
python scripts/train.py --config configs/baseline.yaml

# With segmentation + severity
python scripts/train.py --config configs/segmentation.yaml

# Domain adaptation (DANN)
python scripts/train.py --config configs/domain_adaptation.yaml

# Full hybrid pipeline
python scripts/train.py --config configs/hybrid.yaml

# Custom overrides via CLI
python scripts/train.py --config configs/baseline.yaml --training.epochs 100 --data.batch_size 8

# Resume training
python scripts/train.py --config configs/baseline.yaml --resume checkpoints/baseline_resnet18/last_checkpoint.pth
```

### 4. View Results

```bash
tensorboard --logdir logs/
```

### 5. Evaluate

```bash
# Cross-domain evaluation
python scripts/evaluate.py --config configs/baseline.yaml \
    --checkpoint checkpoints/baseline_resnet18/best_checkpoint.pth \
    --dataset all

# Model profiling (edge suitability)
python scripts/evaluate.py --config configs/hybrid.yaml --profile-only

# With Grad-CAM visualizations
python scripts/evaluate.py --config configs/baseline.yaml \
    --checkpoint checkpoints/baseline_resnet18/best_checkpoint.pth \
    --gradcam
```

### 6. Run Ablation Studies

```bash
python scripts/ablation.py                  # All configs
python scripts/ablation.py --epochs 5       # Quick test
```

### 7. Export for Deployment

```bash
python scripts/export_onnx.py --config configs/hybrid.yaml \
    --checkpoint checkpoints/hybrid_full/best_checkpoint.pth
```

### 8. Single-Image Demo

```bash
python scripts/demo_inference.py --config configs/baseline.yaml \
    --checkpoint checkpoints/baseline_resnet18/best_checkpoint.pth \
    --image path/to/leaf.jpg
```

## ⚙️ Configuration

All hyperparameters live in YAML configs with three-layer priority:
```
default.yaml → experiment.yaml → CLI arguments
```

Key config options:
| Key | Default | Description |
|-----|---------|-------------|
| `model.backbone` | `resnet18` | `resnet18`, `mobilenetv2`, `efficientnet_b0`, `vit_tiny`, `hybrid` |
| `model.use_segmentation` | `false` | Enable U-Net segmentation |
| `model.use_severity` | `false` | Enable severity estimation head |
| `model.use_dann` | `false` | Enable domain-adversarial training |
| `training.amp_enabled` | `true` | Mixed-precision (FP16) training |
| `data.batch_size` | `16` | Reduce to 8 for segmentation |

## 📊 Evaluation Metrics

- **Classification**: Accuracy, Macro F1, Balanced Accuracy
- **Segmentation**: IoU (Dice score)
- **Severity**: MAE/RMSE (regression), Accuracy/F1 (classification)
- **Cross-domain**: Accuracy transfer from PlantVillage to PlantDoc
- **Edge-suitability**: Parameters, GFLOPs, latency (ms), GPU memory (MB)

## 🖥️ Hardware Requirements

- **Minimum**: NVIDIA GPU with 4 GB VRAM (RTX 3050)
- Mixed-precision training keeps memory below 4 GB for batch_size=16
- Segmentation models may need batch_size=8

## 📄 License

MIT
