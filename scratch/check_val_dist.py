
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = r"d:\Client - Deep Plant Disease detection"
sys.path.insert(0, PROJECT_ROOT)

from src.config import load_config
from src.datasets.plantvillage import PlantVillageDataset, CLASS_NAMES

def check_val_distribution():
    pv_dir = os.path.join(PROJECT_ROOT, "data", "processed", "plantvillage")
    
    print(f"Checking validation set at {pv_dir}...")
    dataset = PlantVillageDataset(pv_dir, split="val")
    
    counts = {}
    for _, label in dataset.samples:
        counts[label] = counts.get(label, 0) + 1
    
    print(f"Total validation samples: {len(dataset)}")
    print(f"Total unique classes in val: {len(counts)}")
    
    missing = []
    for i in range(len(CLASS_NAMES)):
        if i not in counts:
            missing.append(CLASS_NAMES[i])
    
    if missing:
        print(f"MISSING CLASSES ({len(missing)}):")
        for m in missing:
            print(f"  - {m}")
    else:
        print("All 38 classes are present in the validation set.")

if __name__ == "__main__":
    check_val_distribution()
