
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = r"d:\Client - Deep Plant Disease detection"
sys.path.insert(0, PROJECT_ROOT)

from src.datasets.plantvillage import PlantVillageDataset, CLASS_NAMES

def check_distribution(split="train"):
    pv_dir = os.path.join(PROJECT_ROOT, "data", "processed", "plantvillage")
    
    print(f"Checking {split} set at {pv_dir}...")
    dataset = PlantVillageDataset(pv_dir, split=split)
    
    counts = {}
    for _, label in dataset.samples:
        counts[label] = counts.get(label, 0) + 1
    
    print(f"Total {split} samples: {len(dataset)}")
    
    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    
    print(f"{'Class Name':<50} {'Count':<10} {'Percentage':<10}")
    print("-" * 75)
    for label, count in sorted_counts:
        name = CLASS_NAMES[label]
        pct = (count / len(dataset)) * 100
        print(f"{name:<50} {count:<10} {pct:>8.2f}%")

if __name__ == "__main__":
    check_distribution("train")
    print("\n")
    check_distribution("val")
