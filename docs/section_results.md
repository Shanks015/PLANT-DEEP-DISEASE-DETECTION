```

```

# Experimental Results and Discussion

## 1. Quantitative Performance Analysis

The table below summarizes the trade-offs between accuracy on lab-controlled (PlantVillage) and in-field (PlantDoc) data, along with computational efficiency metrics.

| Setup                   | DANN          | Params (M)     | GFLOPs         | PV Acc (%)      | PD Acc (%)      | Latency (ms)   |
| ----------------------- | ------------- | -------------- | -------------- | --------------- | --------------- | -------------- |
| ResNet-18 Baseline      | No            | 11.2           | 1.81           | 99.71           | 7.27            | ~3.0           |
| ResNet-18 + DANN        | Yes           | 11.4           | 1.82           | 99.08           | 60.73           | ~3.0           |
| **Hybrid + DANN** | **Yes** | **0.34** | **0.11** | **70.47** | **32.36** | **2.45** |

### Key Observations:

- **Domain Adaptation Impact**: Adding DANN leads to a massive improvement on the target domain (field images), increasing PlantDoc accuracy from **7.27%** to **60.73%** while maintaining near-perfect performance on the source domain.
- **Efficiency Paradox**: The Hybrid model is **33x smaller** and **16x more efficient** (GFLOPs) than ResNet-18. While its absolute accuracy is lower than the adapted ResNet-18, it provides a much stronger baseline for edge devices than a non-adapted model.

## 2. Qualitative Analysis (Grad-CAM)

Visually inspecting the Grad-CAM heatmaps reveals:

- **Baseline Model**: Often focuses on background clutter or non-leaf features when presented with PlantDoc images, leading to poor generalization.
- **DANN-Adapted Models**: Exhibit a clear shift in attention towards leaf lesions and texture patterns, even on novel backgrounds.
- **Hybrid Model**: Despite its small size, the Transformer-based attention mechanism helps maintain a global context of the leaf structure.

## 3. Conclusion for Edge Deployment

For high-performance server-side analysis, **ResNet-18 + DANN** is the preferred choice due to its superior accuracy. However, for real-time mobile or edge applications, the **Hybrid + DANN** approach offers a compelling balance of lightweight design (~1.3MB) and significantly improved field robustness compared to standard baselines.
