import os
import shutil
from pathlib import Path

def merge_plantdoc(src_root, dest_root):
    src_root = os.path.abspath(src_root)
    dest_root = os.path.abspath(dest_root)
    
    # Use \\?\ for Windows long paths
    prefix = ""
    if os.name == 'nt' and not src_root.startswith('\\\\?\\'):
        prefix = "\\\\?\\"

    src_root_p = Path(prefix + src_root)
    dest_root_p = Path(prefix + dest_root)
    
    # Github structure: src_root / [train, test] / [class_folders] / [images]
    for split in ["train", "test"]:
        split_dir = src_root_p / split
        if not split_dir.exists():
            print(f"Split dir not found: {split_dir}")
            continue
            
        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            
            # Target class dir
            target_class_dir = dest_root_p / class_dir.name
            target_class_dir.mkdir(parents=True, exist_ok=True)
            
            # Move files
            for img_path in class_dir.iterdir():
                if img_path.is_file():
                    target_path = target_class_dir / img_path.name
                    # If file exists, rename to avoid collision
                    if target_path.exists():
                        target_path = target_class_dir / f"dup_{img_path.name}"
                    
                    try:
                        shutil.move(str(img_path), str(target_path))
                    except Exception as e:
                        print(f"Failed to move {img_path}: {e}")

if __name__ == "__main__":
    src = "data/raw/plantdoc_extracted/PlantDoc-Dataset-master"
    dest = "data/raw/plantdoc"
    merge_plantdoc(src, dest)
    print("Done merging.")
