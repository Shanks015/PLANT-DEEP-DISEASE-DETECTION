"""
Dataset download and preparation helper.

This script provides utilities to:
1. Download PlantVillage and PlantDoc datasets
2. Split data into train/val/test sets
3. Create the expected folder structure

Usage:
    python scripts/prepare_data.py --dataset plantvillage --data-dir data/
    python scripts/prepare_data.py --dataset plantdoc --data-dir data/
    python scripts/prepare_data.py --dataset all --data-dir data/
"""

import argparse
import os
import shutil
import random
from pathlib import Path

def win_path(path: str | Path) -> str:
    """Add \\?\ prefix to absolute paths on Windows to support long paths."""
    abs_path = os.path.abspath(str(path))
    if os.name == 'nt' and not abs_path.startswith('\\\\?\\'):
        return '\\\\?\\' + abs_path
    return abs_path


def split_dataset(
    source_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    """
    Split a dataset with class-folder structure into train/val/test splits.

    Args:
        source_dir: directory with class-name subfolders
        output_dir: where to create train/val/test subfolders
        train_ratio: fraction for training
        val_ratio: fraction for validation
        test_ratio: fraction for testing
        seed: random seed
    """
    random.seed(seed)
    source_path = Path(win_path(source_dir))
    output_path = Path(win_path(output_dir))

    if not source_path.exists():
        print(f"❌ Source directory not found: {source_dir}")
        print(f"   Please download the dataset first.")
        print(f"   For PlantVillage: https://www.kaggle.com/datasets/emmarex/plantdisease")
        print(f"   For PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset")
        return

    # Count images
    image_counts = []
    class_dirs = sorted([d for d in source_path.iterdir() if d.is_dir()])
    print(f"\n  Found {len(class_dirs)} classes in {source_dir}")

    for split in ["train", "val", "test"]:
        (output_path / split).mkdir(parents=True, exist_ok=True)

    for class_dir in class_dirs:
        class_name = class_dir.name
        images = sorted([
            f for f in class_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
        ])

        if not images:
            continue

        random.shuffle(images)
        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits = {
            "train": [images[i] for i in range(0, n_train)],
            "val": [images[i] for i in range(n_train, n_train + n_val)],
            "test": [images[i] for i in range(n_train + n_val, n)],
        }

        for split_name, split_images in splits.items():
            split_class_dir = output_path / split_name / class_name
            split_class_dir.mkdir(parents=True, exist_ok=True)
            for img in split_images:
                dest = split_class_dir / img.name
                if not dest.exists():
                    shutil.copy2(img, dest)

        image_counts.append(n)
        print(f"    {class_name}: {n} images -> "
              f"train={len(splits['train'])}, "
              f"val={len(splits['val'])}, "
              f"test={len(splits['test'])}")

    total_images = sum(image_counts)
    print(f"\n  [OK] Total: {total_images} images split into {output_dir}")
    for split in ["train", "val", "test"]:
        split_total = sum(
            len(list((output_path / split / d.name).iterdir()))
            for d in class_dirs
            if (output_path / split / d.name).exists()
        )
        print(f"     {split}: {split_total} images")


def main():
    parser = argparse.ArgumentParser(description="Prepare datasets")
    parser.add_argument(
        "--dataset", type=str, default="all",
        choices=["plantvillage", "plantdoc", "field", "all"],
        help="Which dataset to prepare",
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    test_ratio = 1.0 - args.train_ratio - args.val_ratio

    datasets = {
        "plantvillage": {
            "source": os.path.join(args.data_dir, "raw", "PlantVillage"),
            "output": os.path.join(args.data_dir, "processed", "plantvillage"),
        },
        "plantdoc": {
            "source": os.path.join(args.data_dir, "raw", "plantdoc"),
            "output": os.path.join(args.data_dir, "processed", "plantdoc"),
        },
        "field": {
            "source": os.path.join(args.data_dir, "raw", "field"),
            "output": os.path.join(args.data_dir, "processed", "field"),
        },
    }

    targets = [args.dataset] if args.dataset != "all" else ["plantvillage", "plantdoc", "field"]

    for name in targets:
        info = datasets[name]
        print(f"\n{'='*60}")
        print(f"  Preparing: {name}")
        print(f"  Source: {info['source']}")
        print(f"  Output: {info['output']}")
        print(f"{'='*60}")
        split_dataset(
            info["source"],
            info["output"],
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=test_ratio,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
