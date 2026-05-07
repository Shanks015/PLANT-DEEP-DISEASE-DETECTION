#!/bin/bash
set -e

echo "==========================================="
echo "   DEEP PLANT DISEASE DETECTION RUNNER     "
echo "==========================================="

# 1) Baseline
echo -e "\n--- [1/4] Running Baseline ---"
python scripts/train.py --config configs/baseline.yaml
python scripts/evaluate.py --config configs/baseline.yaml --checkpoint checkpoints/baseline_resnet18/best_checkpoint.pth --dataset all

# 2) Segmentation + severity
echo -e "\n--- [2/4] Running Segmentation + Severity ---"
python scripts/train.py --config configs/segmentation.yaml
python scripts/evaluate.py --config configs/segmentation.yaml --checkpoint checkpoints/segmentation_resnet18/best_checkpoint.pth --dataset all

# 3) Domain adaptation (DANN)
echo -e "\n--- [3/4] Running Domain Adaptation (DANN) ---"
python scripts/train.py --config configs/domain_adaptation.yaml
python scripts/evaluate.py --config configs/domain_adaptation.yaml --checkpoint checkpoints/dann_resnet18/best_checkpoint.pth --dataset all

# 4) Lightweight hybrid
echo -e "\n--- [4/4] Running Lightweight Hybrid ---"
python scripts/train.py --config configs/hybrid.yaml
python scripts/evaluate.py --config configs/hybrid.yaml --checkpoint checkpoints/hybrid_full/best_checkpoint.pth --dataset all

echo -e "\n✅ All experiments completed! Check results/last_run_summary.txt and outputs."
