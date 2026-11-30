"""
AgriGenius - Feature Extraction Module
======================================
Extracts 29 numerical handcrafted features:
- 24 RGB Color Histogram Features (8 bins per channel: R, G, B normalized)
- 5 Gray-Level Co-occurrence Matrix (GLCM) Texture Features:
  1. Contrast
  2. Dissimilarity
  3. Homogeneity
  4. Energy
  5. Correlation
"""

import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops
from typing import Union, Optional
from PIL import Image

FEATURE_NAMES = [
    # Red channel histogram bins (8)
    "R_hist_bin_0", "R_hist_bin_1", "R_hist_bin_2", "R_hist_bin_3",
    "R_hist_bin_4", "R_hist_bin_5", "R_hist_bin_6", "R_hist_bin_7",
    # Green channel histogram bins (8)
    "G_hist_bin_0", "G_hist_bin_1", "G_hist_bin_2", "G_hist_bin_3",
    "G_hist_bin_4", "G_hist_bin_5", "G_hist_bin_6", "G_hist_bin_7",
    # Blue channel histogram bins (8)
    "B_hist_bin_0", "B_hist_bin_1", "B_hist_bin_2", "B_hist_bin_3",
    "B_hist_bin_4", "B_hist_bin_5", "B_hist_bin_6", "B_hist_bin_7",
    # GLCM Texture features (5)
    "Texture_Contrast",
    "Texture_Dissimilarity",
    "Texture_Homogeneity",
    "Texture_Energy",
    "Texture_Correlation"
]


def extract_features(image_input: Union[str, np.ndarray, Image.Image]) -> Optional[np.ndarray]:
    """
    Extracts 29 handcrafted features from an image.
    Preserves exact formula from notebook:
    - 24 RGB normalized histogram features (8 bins per channel)
    - 5 GLCM texture features (contrast, dissimilarity, homogeneity, energy, correlation)
    """
    # 1. Image loading and formatting
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
        if img is None:
            return None
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        img_rgb = np.array(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        elif image_input.shape[2] == 4:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
        else:
            img_rgb = image_input.copy()
    else:
        return None

    # Ensure uint8
    if img_rgb.dtype != np.uint8:
        if img_rgb.max() <= 1.0:
            img_rgb = (img_rgb * 255).astype(np.uint8)
        else:
            img_rgb = img_rgb.astype(np.uint8)

    # 2. Extract 24 RGB Color Histogram Features (8 bins per channel)
    color_features = []
    for channel in range(3):
        hist = cv2.calcHist(
            [img_rgb],
            [channel],
            None,
            [8],
            [0, 256]
        )
        hist = cv2.normalize(hist, hist)
        color_features.extend(hist.flatten())

    # 3. Extract 5 GLCM Texture Features
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    # Reduce intensity levels to 32 as per notebook
    gray_reduced = (gray / 8).astype(np.uint8)

    glcm = graycomatrix(
        gray_reduced,
        distances=[1],
        angles=[0],
        levels=32,
        symmetric=True,
        normed=True
    )

    texture_features = [
        float(graycoprops(glcm, "contrast")[0, 0]),
        float(graycoprops(glcm, "dissimilarity")[0, 0]),
        float(graycoprops(glcm, "homogeneity")[0, 0]),
        float(graycoprops(glcm, "energy")[0, 0]),
        float(graycoprops(glcm, "correlation")[0, 0])
    ]

    return np.array(color_features + texture_features, dtype=np.float64)
