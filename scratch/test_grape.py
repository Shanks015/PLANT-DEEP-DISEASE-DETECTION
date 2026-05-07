import os
import sys
from pathlib import Path

# Add leaflens-api to path
api_path = Path(r"d:\Client - Deep Plant Disease detection\leaflens-api")
sys.path.append(str(api_path))

from inference import run_inference

# Find a grape image
grape_dir = Path(r"d:\Client - Deep Plant Disease detection\data\raw\plantdoc\grape leaf black rot")
image_path = grape_dir / "3_21_14-Caption-Black-Rot-leaf-infection..jpg"

if not image_path.exists():
    print(f"Image not found: {image_path}")
    sys.exit(1)

with open(image_path, "rb") as f:
    img_bytes = f.read()

results = run_inference(img_bytes)

print("--- RESULTS ---")
print(f"Classification: {results['classification']}")
print(f"Confidence: {results['confidence'] * 100:.1f}%")
print(f"Severity Score: {results['severity_score'] * 100:.0f}%")
print(f"Lesion Coverage: {results['lesion_coverage_pct']:.1f}%")
print(f"Latency: {results['latency_ms']}ms")
print(f"Consistency: {results['consistency_ok']}")
print(f"Contradiction: {results['contradiction']}")
print("\nTop Classes:")
for cls in results['top_classes']:
    print(f"- {cls['label']}: {cls['prob'] * 100:.1f}%")

# Debug: check Grape___Black_rot
found = False
for cls in results['top_classes']:
    if cls['label'] == "Grape___Black_rot":
        print(f"\nGrape___Black_rot found in top-25: {cls['prob'] * 100:.1f}%")
        found = True
        break
if not found:
    print("\nGrape___Black_rot NOT in top-25")
