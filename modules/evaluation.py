"""
AgriGenius - Model Evaluation Utilities (modules/evaluation.py)
==============================================================
Provides functions for accuracy, precision, recall, F1 (macro and weighted),
confusion matrix generation, and ROC/PR curve data extraction.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve
)
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes standard evaluation metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    }


def generate_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Returns the NxN confusion matrix."""
    return confusion_matrix(y_true, y_pred)


def generate_classification_report_df(y_true: np.ndarray, y_pred: np.ndarray, target_names: List[str]) -> pd.DataFrame:
    """Returns classification report as a structured pandas DataFrame."""
    report_dict = classification_report(y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    return pd.DataFrame(report_dict).transpose()


def compute_multiclass_roc(y_true: np.ndarray, y_prob: np.ndarray, n_classes: int = 38) -> Dict[int, Dict[str, Any]]:
    """Calculates One-vs-Rest ROC curve and AUC for each class."""
    y_bin = label_binarize(y_true, classes=range(n_classes))
    roc_dict = {}
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_dict[i] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": float(auc(fpr, tpr))
        }
    return roc_dict
