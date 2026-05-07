import urllib.request
import zipfile
import os
import io
import shutil
from pathlib import Path

def download_and_extract_plantdoc(url, extract_to):
    print(f"Downloading {url}...")
    try:
        # User-agent might be needed for some sites
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            zip_data = response.read()
    except Exception as e:
        print(f"Failed to download: {e}")
        return

    print("Extracting and cleaning names...")
    extract_abs = os.path.abspath(extract_to)
    # Ensure extract_to exists
    os.makedirs(extract_abs, exist_ok=True)
    
    # Use \\?\ for Windows long paths if needed
    prefix = ""
    if os.name == 'nt' and not extract_abs.startswith('\\\\?\\'):
        prefix = "\\\\?\\"

    with zipfile.ZipFile(io.BytesIO(zip_data)) as z:
        for info in z.infolist():
            # Clean each part of the path separately
            parts = info.filename.replace('\\', '/').split('/')
            clean_parts = []
            for part in parts:
                # Remove invalid characters for Windows
                clean_part = "".join(c if c not in '<>:"/\\|?*' else '_' for c in part)
                # Trim trailing dots and spaces (invalid on Windows)
                clean_part = clean_part.strip('. ')
                if clean_part:
                    clean_parts.append(clean_part)
            
            if not clean_parts:
                continue
                
            clean_name = os.path.sep.join(clean_parts)
            target_path = prefix + os.path.join(extract_abs, clean_name)
            
            if info.is_dir():
                os.makedirs(target_path, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                try:
                    with z.open(info) as source, open(target_path, "wb") as target:
                        shutil.copyfileobj(source, target)
                except Exception as e:
                    print(f"  Failed to extract {info.filename} to {target_path}: {e}")

    print(f"Done. Extracted to {extract_abs}")

if __name__ == "__main__":
    url = "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"
    extract_to = "data/raw/plantdoc_extracted"
    download_and_extract_plantdoc(url, extract_to)
