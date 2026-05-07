
import sys
import os

# Add relevant paths
sys.path.append(r"d:\Client - Deep Plant Disease detection")

from src.datasets.plantvillage import CLASS_NAMES as TRAIN_CLASSES

# Manually extract PLANT_CLASSES from inference.py to be sure
PLANT_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy", "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
    "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy", "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot", "Peach___healthy", "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy", "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy", "Tomato___Bacterial_spot",
    "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites_Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]

print(f"Train classes count: {len(TRAIN_CLASSES)}")
print(f"API classes count: {len(PLANT_CLASSES)}")

def normalize(s):
    return "".join(c for c in s.lower() if c.isalnum())

mismatch = False
for i in range(min(len(TRAIN_CLASSES), len(PLANT_CLASSES))):
    t = TRAIN_CLASSES[i]
    p = PLANT_CLASSES[i]
    if t != p:
        print(f"Exact Mismatch at index {i}:")
        print(f"  Train: '{t}'")
        print(f"  API:   '{p}'")
        mismatch = True

if not mismatch and len(TRAIN_CLASSES) == len(PLANT_CLASSES):
    print("Classes match EXACTLY.")
elif not mismatch:
    print("Classes match up to min length, but total count differs.")
