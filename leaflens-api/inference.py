"""
LeafLens Inference Engine
Wraps hybrid_multitask.onnx to produce:
- Classification (label + confidence + top-k)
- Segmentation mask (acid-green PNG, base64)
- Severity score (0-1, with overlay PNG)
- GradCAM-style heatmap (overlay PNG)
- Consistency check (healthy vs severity contradiction)
"""
import os
import io
import base64
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter
import cv2
import onnxruntime as ort

# ─── Constants ────────────────────────────────────────────────────────────────

MODEL_PATH = Path(__file__).parent.parent / "exports" / "hybrid_multitask.onnx"

# PlantVillage 38-class labels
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

# Classes that are "healthy" — used for consistency check
HEALTHY_INDICES = {i for i, c in enumerate(PLANT_CLASSES) if "healthy" in c.lower()}

# Severity thresholds
SEVERITY_LABELS = [(0.3, "LOW"), (0.6, "MODERATE"), (0.85, "HIGH"), (1.01, "CRITICAL")]

# ImageNet normalization
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ─── Session (lazy singleton) ─────────────────────────────────────────────────

_session: Optional[ort.InferenceSession] = None

def get_session() -> ort.InferenceSession:
    global _session
    if _session is None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts)
        print(f"[LeafLens] ONNX model loaded from {MODEL_PATH}")
    return _session


# ─── Preprocessing ────────────────────────────────────────────────────────────

def preprocess(image: Image.Image) -> tuple[np.ndarray, Image.Image]:
    """
    PIL Image → (tensor, cropped_image)
    Matches training validation transforms: Resize(256) → CenterCrop(224) → Normalize.
    """
    # 1. Resize to 256 (keeping aspect ratio)
    w, h = image.size
    scale = 256 / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    # Use LANCZOS for higher quality downsampling
    img = image.convert("RGB").resize((new_w, new_h), Image.LANCZOS)
    
    # 2. Center crop to 224
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    right = left + 224
    bottom = top + 224
    cropped_img = img.crop((left, top, right, bottom))
    
    # 3. Normalize
    arr = np.array(cropped_img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = arr.transpose(2, 0, 1)          # HWC → CHW
    return np.expand_dims(arr, 0), cropped_img


# ─── Visualization helpers ────────────────────────────────────────────────────

def _to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _apply_colormap(gray: np.ndarray, cmap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """gray (H,W) float 0-1 → BGR uint8 colormap."""
    gray_u8 = (gray * 255).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray_u8, cmap)


def make_heatmap_overlay(original: Image.Image, heatmap: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Blend GradCAM heatmap over original image."""
    orig_np = np.array(original.convert("RGB").resize((224, 224)))
    heat_bgr = _apply_colormap(heatmap, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (orig_np * (1 - alpha) + heat_rgb * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def get_leaf_mask(image_np: np.ndarray) -> np.ndarray:
    """
    Robust foreground extraction using HSV Saturation + Hue (Green) channels.
    Better handles busy real-world backgrounds.
    """
    hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
    
    # 1. Saturation mask (removes whites/grays/blacks)
    _, s_mask = cv2.threshold(hsv[:, :, 1], 45, 255, cv2.THRESH_BINARY)
    
    # 2. Green Hue mask (typical leaf colors)
    # Hue in OpenCV is [0, 180]. Green is roughly [35, 85]
    lower_green = np.array([30, 40, 40])
    upper_green = np.array([95, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # 3. Combine: must be green OR high saturation (for red/yellow/autumn leaves)
    combined = cv2.bitwise_or(s_mask, green_mask)
    
    # 4. Clean up
    kernel = np.ones((5, 5), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel) # remove noise
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel) # fill holes
    
    return combined.astype(np.float32) / 255.0


def make_seg_overlay(original: Image.Image, lesion_mask: np.ndarray, leaf_mask: np.ndarray, confidence: float = 1.0, severity: float = 0.0) -> Image.Image:
    """Overlay segmentation mask clipped by leaf body with confidence-based alpha."""
    orig_np = np.array(original.convert("RGB").resize((224, 224))).copy()
    
    # 1. Use the model-predicted leaf mask instead of heuristic
    leaf_body = (leaf_mask > 0.35).astype(np.float32) # slightly more inclusive
    
    # 2. Adaptive thresholding for lesions
    # If severity is moderate, we lower the threshold to show "suspected" regions
    threshold = 0.35
    if severity > 0.25:
        threshold = max(0.12, 0.35 - (severity - 0.25) * 0.8)
    
    # 3. Clip lesion mask by leaf body
    clipped_mask = lesion_mask * leaf_body
    
    # 4. Binary mask for overlay
    binary = (clipped_mask > threshold).astype(np.uint8)
    
    # 5. Confidence-based opacity (higher minimum for visibility)
    alpha_base = 0.35 + (confidence * 0.45)
    
    # Acid-green overlay: #CCFF00 = (204, 255, 0)
    green_overlay = np.zeros_like(orig_np)
    green_overlay[:, :] = [204, 255, 0]
    
    # Blend only where mask is active and on leaf
    active = (binary == 1)
    orig_np[active] = (orig_np[active] * (1 - alpha_base) + green_overlay[active] * alpha_base).astype(np.uint8)
    
    # Coverage relative to leaf area
    leaf_area = float(leaf_body.sum())
    lesion_area = float(binary.sum())
    coverage_pct = (lesion_area / max(leaf_area, 1.0)) * 100.0
    
    return Image.fromarray(orig_np), coverage_pct


def make_severity_overlay(original: Image.Image, severity: float) -> Image.Image:
    """Severity heatmap encoded as a gradient image."""
    orig_np = np.array(original.convert("RGB").resize((224, 224)))
    # Create a radial severity gradient
    h, w = 224, 224
    cx, cy = w // 2, h // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
    dist = (dist / dist.max()).astype(np.float32)
    sev_map = (1 - dist) * severity   # stronger in center
    sev_bgr = _apply_colormap(sev_map, cv2.COLORMAP_SUMMER if severity < 0.4 else cv2.COLORMAP_HOT)
    sev_rgb = cv2.cvtColor(sev_bgr, cv2.COLOR_BGR2RGB)
    alpha = 0.4
    blended = (orig_np * (1 - alpha) + sev_rgb * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def approx_gradcam(logits: np.ndarray, features: Optional[np.ndarray]) -> np.ndarray:
    """
    Approximate GradCAM using segmentation features as a proxy for attention.
    Instead of simple mean, we weight the 'leaf' and 'lesion' channels higher
    to show where the model is looking for plant-specific features.
    """
    if features is not None and features.ndim == 4:
        # features: (1, 3, H, W) - [background, leaf, lesion]
        feat = features[0]
        
        # Softmax over channels to get attention-like map
        # (subtracting background influence)
        # Weight lesion (index 2) twice as much as leaf (index 1)
        cam = (feat[1] * 0.4 + feat[2] * 0.6)
        
        # Normalize
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        # Resize to 224x224
        cam_u8 = (cam * 255).astype(np.uint8)
        cam_resized = cv2.resize(cam_u8, (224, 224), interpolation=cv2.INTER_CUBIC)
        return cam_resized.astype(np.float32) / 255.0
    else:
        # Fallback: uniform gradient
        return np.ones((224, 224), dtype=np.float32) * 0.5


def get_severity_label(score: float) -> str:
    for thresh, label in SEVERITY_LABELS:
        if score < thresh:
            return label
    return "CRITICAL"


def arbitrate_outputs(top_idx: int, top_classes: list, severity: float, coverage: float, leaf_coverage: float) -> tuple[int, str, bool, str, float]:
    """
    Arbitrates between classification, severity, and segmentation heads.
    Returns: (new_top_idx, status_msg, is_arb, reason, adjusted_confidence)
    """
    confidence = top_classes[0]["prob"]
    
    # CASE 0: No leaf detected
    if leaf_coverage < 1.0:
        return top_idx, "No Leaf Detected", False, "Physical analysis suggests no plant leaf is present in the frame.", confidence

    # ─── SPECIES-LEVEL ARBITRATION ───
    # If confidence is low, check if another species has higher aggregate confidence
    if confidence < 0.45:
        species_probs = {}
        for cls_info in top_classes[:20]: # Check top-20
            label = cls_info["label"]
            species = label.split("___")[0] if "___" in label else label
            species_probs[species] = species_probs.get(species, 0.0) + cls_info["prob"]
        
        # Find best species
        best_species = max(species_probs, key=species_probs.get)
        top_label = PLANT_CLASSES[top_idx]
        top_species = top_label.split("___")[0] if "___" in top_label else top_label
        
        # Lowered threshold to 1.05 (5% advantage) to be more sensitive to correct species
        if best_species != top_species and species_probs[best_species] > confidence * 1.05:
            # Promote the best class of the dominant species
            for cls_info in top_classes:
                cand_species = cls_info["label"].split("___")[0] if "___" in cls_info["label"] else cls_info["label"]
                if cand_species == best_species:
                    promoted_idx = PLANT_CLASSES.index(cls_info["label"])
                    # Use aggregate species probability as the new confidence score
                    return promoted_idx, "Arbitrated (Species Grouping)", True, f"Aggregate species confidence favors {best_species} over {top_species}.", species_probs[best_species]

    is_healthy = top_idx in HEALTHY_INDICES
    top_label = PLANT_CLASSES[top_idx]
    top_species = top_label.split("___")[0] if "___" in top_label else top_label
    
    # CASE 1: High confidence Healthy
    if is_healthy and confidence > 0.85:
        return top_idx, "Consistent", True, "High confidence healthy; physical analysis confirms no significant pathology.", confidence
        
    # CASE 2: Healthy predicted but visual evidence of disease (lesions detected)
    # Lowered thresholds to catch emerging pathologies (matching Apple scan sensitivity)
    if is_healthy and ((coverage > 5.0 and severity > 0.15) or (severity > 0.35)):
        # Collect all potential disease candidates
        candidates = []
        for cls_info in top_classes:
            if cls_info["prob"] < 0.005: continue
            cand_label = cls_info["label"]
            if "___" not in cand_label or "healthy" in cand_label.lower(): continue
            
            cand_species = cand_label.split("___")[0]
            disease_name = cand_label.split("___")[1]
            
            # 1. Same-species candidate
            if cand_species == top_species:
                candidates.append({
                    "idx": PLANT_CLASSES.index(cand_label),
                    "prob": cls_info["prob"],
                    "label": cand_label,
                    "reason": "Arbitrated (Visual Bias)"
                })
            # 2. Cross-species candidate (mapping)
            else:
                mapped_label = f"{top_species}___{disease_name}"
                if mapped_label in PLANT_CLASSES:
                    candidates.append({
                        "idx": PLANT_CLASSES.index(mapped_label),
                        "prob": cls_info["prob"],
                        "label": mapped_label,
                        "source": cand_label,
                        "reason": "Arbitrated (Cross-Species Mapping)"
                    })
        
        if candidates:
            # Pick the candidate with the highest source probability
            best_cand = max(candidates, key=lambda x: x["prob"])
            species_agg = sum(c["prob"] for c in top_classes if (c["label"].split("___")[0] if "___" in c["label"] else c["label"]) == top_species)
            
            reason = best_cand["reason"]
            msg = f"Visual features suggest {best_cand['label']} despite high healthy probability."
            if "source" in best_cand:
                msg = f"Detected {best_cand['label'].split('___')[1]} features (identified as {best_cand['source']}) on a {top_species} leaf."
            
            # Boost confidence for mapped results if they were strong in other species
            final_conf = max(species_agg, best_cand["prob"] * 3)
            return best_cand["idx"], reason, True, msg, final_conf

        if confidence < 0.4:
             return top_idx, "Uncertain identification", False, f"Low confidence {top_species} identification. Physical analysis shows potential lesions but no clear disease match.", confidence

        return top_idx, "Uncertain (Contradiction)", False, f"Healthy {top_species} predicted but visual analysis detected significant physical anomalies.", confidence

    return top_idx, "Consistent", False, None, confidence


def check_consistency(class_idx: int, severity: float) -> tuple[bool, Optional[str]]:
    """Legacy consistency check – now secondary to arbitrate_outputs."""
    is_healthy = class_idx in HEALTHY_INDICES
    if is_healthy and severity > 0.5:
        return False, "Logical contradiction: Healthy label vs. Significant physical anomalies detected."
    return True, None


from gemini_arbiter import GeminiArbiter

# Initialize Gemini Arbiter
gemini = GeminiArbiter()

# ─── Main inference function ───────────────────────────────────────────────────

def run_inference(image_bytes: bytes) -> dict:
    """
    Run full LeafLens inference pipeline with Gemini fallback.
    """
    # ─── GEMINI PRE-VALIDATION (The 'Loophole') ───────────────────────────
    # Identify if it's a leaf and get species hint from Gemini
    g_info = gemini.identify_leaf(image_bytes, valid_classes=PLANT_CLASSES)
    
    if g_info.get("is_leaf") is False:
        return {
            "classification": "NOT_A_LEAF",
            "confidence": 1.0,
            "top_classes": [],
            "severity_score": 0.0,
            "severity_label": "N/A",
            "consistency_ok": False,
            "contradiction": f"Gemini Analysis: {g_info.get('explanation', 'Image does not appear to be a plant leaf.')}",
            "lesion_coverage_pct": 0.0,
            "latency_ms": 0.0,
            "heatmap_b64": None,
            "mask_b64": None,
            "overlay_b64": None,
            "original_b64": None,
        }

    # Load image
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    # Preprocess
    tensor, model_input_img = preprocess(image)

    # Run ONNX inference
    session = get_session()
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]

    t0 = time.perf_counter()
    outputs = session.run(output_names, {input_name: tensor})
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    # Parse outputs
    result_map = {name: val for name, val in zip(output_names, outputs)}

    # Classification
    cls_key = next((k for k in output_names if ("cls" in k or "class" in k) and "seg" not in k), output_names[0])
    cls_logits = result_map[cls_key]  # (1, 38)
    cls_probs = np.exp(cls_logits[0]) / np.exp(cls_logits[0]).sum()
    
    # ─── GEMINI HINT INTEGRATION ──────────────────────────────────────────
    g_hint_class = g_info.get("predicted_class")
    if g_hint_class and g_hint_class != "None":
        if g_hint_class in PLANT_CLASSES:
            g_idx = PLANT_CLASSES.index(g_hint_class)
            # Apply a massive boost (prioritize Gemini for the identification)
            cls_probs[g_idx] *= 100.0
            cls_probs = cls_probs / cls_probs.sum()
            print(f"[LeafLens] Gemini Hint: {g_hint_class} (Applied 100x boost)")
        else:
            print(f"[LeafLens] Gemini Hint REJECTED: '{g_hint_class}' not in PLANT_CLASSES")

    top_idx = int(np.argmax(cls_probs))
    confidence = float(cls_probs[top_idx])
    predicted_class = PLANT_CLASSES[top_idx] if top_idx < len(PLANT_CLASSES) else f"Class_{top_idx}"

    # Top-25 classes for arbitration visibility
    top25_idx = np.argsort(cls_probs)[::-1][:25]
    top_classes = [
        {"label": PLANT_CLASSES[i] if i < len(PLANT_CLASSES) else f"Class_{i}",
         "prob": round(float(cls_probs[i]), 4)}
        for i in top25_idx
    ]
    
    print(f"[LeafLens] Top Predictions: {[c['label'] + ' (' + str(round(c['prob']*100, 1)) + '%)' for c in top_classes[:10]]}")

    # Segmentation mask
    seg_key = next((k for k in output_names if "seg" in k or "mask" in k), None)
    if seg_key:
        seg_raw = result_map[seg_key]  # Expect (1, 3, H, W)
        if seg_raw.ndim == 4 and seg_raw.shape[1] == 3:
            # Multi-class: [0: background, 1: leaf, 2: lesion]
            # Use Softmax for 3-channel output
            seg_exp = np.exp(seg_raw[0] - np.max(seg_raw[0], axis=0)) # shift for stability
            seg_probs = seg_exp / seg_exp.sum(axis=0)
            
            leaf_mask = cv2.resize(seg_probs[1], (224, 224))
            lesion_mask = cv2.resize(seg_probs[2], (224, 224))
        else:
            # Fallback for binary or malformed mask
            seg_map = seg_raw[0, 0] if seg_raw.ndim == 4 else seg_raw[0]
            lesion_mask = 1 / (1 + np.exp(-seg_map))
            lesion_mask = cv2.resize(lesion_mask.astype(np.float32), (224, 224))
            leaf_mask = np.ones((224, 224), dtype=np.float32) # Assume whole image is leaf
    else:
        lesion_mask = np.zeros((224, 224), dtype=np.float32)
        leaf_mask = np.zeros((224, 224), dtype=np.float32)

    # Severity
    sev_key = next((k for k in output_names if "sev" in k or "severity" in k), None)
    if sev_key:
        sev_raw = result_map[sev_key]  # (1, 1) or scalar
        severity_score = float(np.clip(sev_raw.flatten()[0], 0.0, 1.0))
        # Apply sigmoid if not already in [0,1] range
        if abs(severity_score) > 1.5:
            severity_score = float(1 / (1 + np.exp(-sev_raw.flatten()[0])))
    else:
        # Fallback: estimate from classification confidence
        severity_score = 0.0 if top_idx in HEALTHY_INDICES else float(confidence * 0.8)

    severity_score = round(severity_score, 4)
    severity_label = get_severity_label(severity_score)

    # Severity distribution (calculated based on Gaussian spread around the score)
    sevs = [0.15, 0.45, 0.72, 0.95]  # Centers for Low, Moderate, High, Critical
    sigma = 0.15
    dist = [np.exp(-((severity_score - s)**2) / (2 * sigma**2)) for s in sevs]
    dist_sum = sum(dist)
    severity_distribution = {
        "low": round(dist[0] / dist_sum, 4),
        "moderate": round(dist[1] / dist_sum, 4),
        "high": round(dist[2] / dist_sum, 4),
        "critical": round(dist[3] / dist_sum, 4)
    }

    # ─── NEURAL ARBITRATION ────────────────────────────────────────────────
    # Resolve contradictions between heads before returning
    # Use the model-predicted lesion mask for coverage
    leaf_sum = float(leaf_mask.sum())
    coverage_pct = (float(lesion_mask.sum()) / max(leaf_sum, 1.0)) * 100.0
    leaf_coverage_img_pct = (leaf_sum / (224 * 224)) * 100.0
    
    final_idx, arb_status, is_arb, arb_reason, adjusted_confidence = arbitrate_outputs(
        top_idx, top_classes, severity_score, coverage_pct, leaf_coverage_img_pct
    )
    
    # Update confidence to reflect arbitration/aggregation
    confidence = adjusted_confidence
    
    if arb_status == "Consistent" and final_idx in HEALTHY_INDICES:
        # CASE 1: High confidence healthy - clean up noise
        severity_score = 0.0
        coverage_pct = 0.0
        lesion_mask = np.zeros_like(lesion_mask)
    elif is_arb and "Arbitrated" in arb_status:
            # CASE 2: Promoted a disease candidate
            top_idx = final_idx
            predicted_class = PLANT_CLASSES[top_idx]
            severity_label = get_severity_label(severity_score)
            # Re-generate labels with the 'Adjusted' tag
            predicted_class = f"{predicted_class} (Adjusted)"

    # Final Consistency check (legacy flag)
    consistency_ok, contradiction = check_consistency(top_idx, severity_score)
    if arb_reason:
        contradiction = arb_reason

    # Re-generate visualizations if noise was suppressed or class changed
    # (Simplified: just keep existing but update the metadata)

    # GradCAM approximation from seg features
    heatmap_np = approx_gradcam(cls_logits, seg_raw[np.newaxis] if seg_key else None)
    heatmap_img = make_heatmap_overlay(model_input_img, heatmap_np)

    # Segmentation overlay
    seg_overlay_img, coverage_pct = make_seg_overlay(model_input_img, lesion_mask, leaf_mask, confidence=confidence, severity=severity_score)

    # Severity overlay
    sev_overlay_img = make_severity_overlay(model_input_img, severity_score)

    return {
        "classification": predicted_class,
        "confidence": round(confidence, 4),
        "top_classes": top_classes,
        "severity_score": severity_score,
        "severity_label": severity_label,
        "severity_distribution": severity_distribution,
        "consistency_ok": consistency_ok,
        "contradiction": contradiction,
        "lesion_coverage_pct": round(coverage_pct, 1),
        "latency_ms": latency_ms,
        "heatmap_b64": _to_b64(heatmap_img),
        "mask_b64": _to_b64(seg_overlay_img),
        "overlay_b64": _to_b64(sev_overlay_img),
        "original_b64": _to_b64(model_input_img),
    }