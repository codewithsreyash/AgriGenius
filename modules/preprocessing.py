"""
AgriGenius - Preprocessing Module
=================================
Utilities for image loading, validation, normalization,
corruption checking, duplicate detection, and label mapping.
"""

import os
import cv2
import hashlib
import numpy as np
from PIL import Image
from typing import Tuple, Optional, List, Dict
from sklearn.preprocessing import LabelEncoder


CLASS_NAMES_38 = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]


def get_default_label_encoder() -> LabelEncoder:
    """Returns a fitted LabelEncoder for the 38 PlantVillage classes."""
    le = LabelEncoder()
    le.fit(CLASS_NAMES_38)
    return le


def check_image_corruption(image_input) -> Tuple[bool, str]:
    """
    Checks if an image is corrupt or unreadable.
    Returns (is_valid, message).
    """
    try:
        if isinstance(image_input, (str, os.PathLike)):
            if not os.path.exists(image_input):
                return False, "File does not exist."
            with Image.open(image_input) as img:
                img.verify()
            cv_img = cv2.imread(str(image_input))
            if cv_img is None:
                return False, "OpenCV failed to decode image."
            if cv_img.shape[0] < 10 or cv_img.shape[1] < 10:
                return False, f"Image dimensions too small: {cv_img.shape}."
        elif isinstance(image_input, np.ndarray):
            if image_input.size == 0:
                return False, "Image array is empty."
            if image_input.ndim not in (2, 3):
                return False, f"Invalid number of dimensions: {image_input.ndim}."
        elif isinstance(image_input, Image.Image):
            if image_input.width < 10 or image_input.height < 10:
                return False, f"PIL image dimensions too small: ({image_input.width}, {image_input.height})."
        return True, "Image is valid and intact."
    except Exception as e:
        return False, f"Image corruption error: {str(e)}"


def compute_image_hash(image_input) -> str:
    """Computes MD5 hash of an image for duplicate detection."""
    if isinstance(image_input, str):
        with open(image_input, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    elif isinstance(image_input, np.ndarray):
        return hashlib.md5(image_input.tobytes()).hexdigest()
    elif isinstance(image_input, Image.Image):
        return hashlib.md5(image_input.tobytes()).hexdigest()
    return ""


def preprocess_for_mobilenet(image_input, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Resizes image to 224x224 and applies MobileNetV2 normalization: (pixel / 127.5) - 1.0.
    Output range: [-1.0, 1.0].
    Shape: (1, 224, 224, 3).
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        raise ValueError("Unsupported image type")

    img_resized = img.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.array(img_resized, dtype=np.float32)
    # MobileNetV2 preprocess: scale to [-1, 1]
    norm_arr = (arr / 127.5) - 1.0
    return np.expand_dims(norm_arr, axis=0)


def format_class_name(raw_name: str) -> Tuple[str, str]:
    """
    Parses 'Crop___Disease' into ('Crop', 'Disease').
    """
    parts = raw_name.split("___")
    crop = parts[0].replace("_", " ").strip()
    disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else "Unknown"
    return crop, disease
