"""
AgriGenius - PCA Analysis Module (modules/pca_analysis.py)
==========================================================
Encapsulates Principal Component Analysis on 29 color-texture features:
- Variance ratio & cumulative variance
- Scree plot data
- 2D / 3D dimension reductions
- Feature loadings analysis
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, List
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class AgriPCA:
    """Wrapper for Principal Component Analysis on agricultural features."""

    def __init__(self, n_components: int = 10, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Scales features and computes principal components."""
        X_scaled = self.scaler.fit_transform(X)
        X_pca = self.pca.fit_transform(X_scaled)
        self.is_fitted = True
        return X_pca

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Projects new observations into existing PCA space."""
        if not self.is_fitted:
            raise ValueError("PCA model must be fitted first.")
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)

    def get_variance_summary(self) -> pd.DataFrame:
        """Returns explained and cumulative variance table."""
        if not self.is_fitted:
            raise ValueError("PCA model must be fitted first.")
        exp_var = self.pca.explained_variance_ratio_
        cum_var = np.cumsum(exp_var)
        return pd.DataFrame({
            "Principal Component": [f"PC{i+1}" for i in range(len(exp_var))],
            "Explained Variance Ratio": exp_var,
            "Cumulative Variance Ratio": cum_var
        })

    def get_feature_loadings(self, feature_names: List[str]) -> pd.DataFrame:
        """Returns loadings of original features onto the top principal components."""
        loadings = self.pca.components_[:3].T  # top 3 components
        return pd.DataFrame(
            loadings,
            index=feature_names,
            columns=["PC1_Loading", "PC2_Loading", "PC3_Loading"]
        )
