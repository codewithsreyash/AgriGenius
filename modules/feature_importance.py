"""
AgriGenius - Feature Importance & Explainable AI (modules/feature_importance.py)
==============================================================================
Extracts Mean Decrease in Impurity (MDI) from Random Forest classifier
and provides biological and agronomic explanations for feature rankings.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any


def get_feature_importances(rf_model, feature_names: List[str]) -> pd.DataFrame:
    """Extracts sorted feature importance DataFrame from a trained Random Forest model."""
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    data = []
    for rank, idx in enumerate(indices):
        name = feature_names[idx]
        imp = importances[idx]

        # Biological categorization
        if "R_hist" in name:
            category = "Red Channel Histogram (Necrosis/Rusts)"
            rationale = "Measures necrotic brown lesions, rust pustules, and purpling."
        elif "G_hist" in name:
            category = "Green Channel Histogram (Chlorophyll Spectrum)"
            rationale = "Directly gauges intact chlorophyll vs chlorotic yellowing/loss."
        elif "B_hist" in name:
            category = "Blue Channel Histogram (Deep Shadows/Molds)"
            rationale = "Quantifies dark water-soaked oily spots and shadow relief."
        elif "Contrast" in name:
            category = "GLCM Texture Contrast"
            rationale = "Measures local intensity variation between diseased patches and blade."
        elif "Dissimilarity" in name:
            category = "GLCM Texture Dissimilarity"
            rationale = "Gauges lesion boundary sharpness and irregular margins."
        elif "Homogeneity" in name:
            category = "GLCM Texture Homogeneity"
            rationale = "Captures smooth leaf surface consistency vs fragmented blights."
        elif "Energy" in name:
            category = "GLCM Texture Energy"
            rationale = "Measures textural uniformity across the leaf blade."
        else:
            category = "GLCM Texture Correlation"
            rationale = "Quantifies linear pixel dependencies along veins."

        data.append({
            "Rank": rank + 1,
            "Feature Name": name,
            "Importance (MDI)": imp,
            "Importance (%)": round(imp * 100, 2),
            "Category": category,
            "Agronomic Rationale": rationale
        })

    return pd.DataFrame(data)
