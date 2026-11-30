"""
AgriGenius - Deep Disease Model (TFLite) Evaluation on Real PlantVillage Data
=============================================================================
Evaluates models/plant_disease_model.tflite on the SAME stratified test split
used by train_and_evaluate.py (seed=42, 70:15:15), plus robustness variants:
- original test images
- horizontally flipped
- rotated (+/-15 degrees)
- brightness jitter
- slight Gaussian blur

Metrics produced (never hardcoded):
accuracy, macro precision/recall/F1, weighted F1, per-class recall,
38x38 confusion matrix, top-3 accuracy.

Outputs:
    outputs/results/deep_model_evaluation.json
    outputs/results/deep_confusion_matrix.npy
    updates outputs/results/final_model_evaluation.csv (prepends TFLite row)
    outputs/visualizations/confusion_matrix_deep_38x38.png
"""

import os
# IMPORTANT: import TensorFlow Lite FIRST. On Windows, loading scipy/sklearn
# DLLs before TF causes "DLL initialization routine failed" for
# _pywrap_tensorflow_internal.
from tensorflow.lite.python.interpreter import Interpreter  # noqa: F401

import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from modules.preprocessing import CLASS_NAMES_38
from train_and_evaluate import build_dataset_manifest, stratified_path_split

SEED = 42
MODEL_PATH = os.path.join("models", "plant_disease_model.tflite")
CLASSES_PATH = os.path.join("data", "class_names.json")
PER_CLASS_CAP = 40  # max test images per class for the deep eval

os.makedirs("outputs/results", exist_ok=True)
os.makedirs("outputs/visualizations", exist_ok=True)


def load_interpreter():
    interp = Interpreter(model_path=MODEL_PATH)
    interp.allocate_tensors()
    return interp, interp.get_input_details()[0], interp.get_output_details()[0]


def preprocess(pil_img):
    img = pil_img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_batch(interp, in_d, out_d, pil_imgs):
    """TFLite inference. The interpreter is allocated for batch=1, so we
    iterate single images and stack the results."""
    probs = []
    for im in pil_imgs:
        batch = preprocess(im)
        interp.set_tensor(in_d["index"], batch.astype(np.float32))
        interp.invoke()
        probs.append(interp.get_tensor(out_d["index"])[0])
    return np.stack(probs, axis=0)


def sample_test_paths(p_test, y_test):
    """Stratified cap: up to PER_CLASS_CAP images per class."""
    rng = np.random.RandomState(SEED)
    chosen = []
    for c in range(len(CLASS_NAMES_38)):
        idxs = np.where(y_test == c)[0]
        if len(idxs) > PER_CLASS_CAP:
            idxs = rng.choice(idxs, PER_CLASS_CAP, replace=False)
        chosen.extend(idxs.tolist())
    chosen = sorted(chosen)
    return [p_test[i] for i in chosen], np.array([y_test[i] for i in chosen])


def augment_variants(pil_img):
    """Robustness variants: flip, rotate, brightness, blur."""
    arr = np.array(pil_img.convert("RGB"))
    variants = {}
    variants["hflip"] = Image.fromarray(arr[:, ::-1, :])
    variants["rot15"] = pil_img.rotate(15, resample=Image.Resampling.BILINEAR)
    variants["rot-15"] = pil_img.rotate(-15, resample=Image.Resampling.BILINEAR)
    bright = np.clip(arr.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
    variants["bright"] = Image.fromarray(bright)
    dark = np.clip(arr.astype(np.float32) * 0.75, 0, 255).astype(np.uint8)
    variants["dark"] = Image.fromarray(dark)
    blur = cv2.GaussianBlur(arr, (5, 5), 0)
    variants["blur"] = Image.fromarray(blur)
    return variants


def evaluate_set(interp, in_d, out_d, paths, labels, batch_size=32, tag=""):
    """Runs inference over image paths; returns probs, preds, metrics dict."""
    all_probs, all_preds, all_labels = [], [], []
    t0 = time.time()
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        probs = predict_batch(interp, in_d, out_d, imgs)
        all_probs.append(probs)
        all_preds.extend(np.argmax(probs, axis=1).tolist())
        all_labels.extend(labels[start:start + batch_size].tolist())
        if (start // batch_size) % 10 == 0:
            print(f"  {tag} {start}/{len(paths)} ({time.time()-t0:.0f}s)", flush=True)
    probs = np.vstack(all_probs)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    metrics = {
        "n_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "top3_accuracy": float(np.mean([
            y_true[i] in np.argsort(probs[i])[-3:] for i in range(len(y_true))])),
    }
    per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    metrics["per_class_recall"] = {
        CLASS_NAMES_38[i]: float(per_class_recall[i]) for i in range(len(CLASS_NAMES_38))
    }
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    metrics["classification_report"] = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES_38,
        output_dict=True, zero_division=0)
    print(f"  {tag} DONE: acc={metrics['accuracy']*100:.2f}% "
          f"macroF1={metrics['macro_f1']:.4f} top3={metrics['top3_accuracy']*100:.2f}%")
    return metrics, probs, y_true, y_pred


def main():
    manifest = build_dataset_manifest()
    p_train, p_val, p_test, y_train, y_val, y_test = stratified_path_split(manifest)
    paths, labels = sample_test_paths(p_test, y_test)
    print(f"Deep eval sample: {len(paths)} images from the locked test split")

    with open(CLASSES_PATH, encoding="utf-8") as f:
        class_names = json.load(f)
    assert class_names == CLASS_NAMES_38, "class_names.json mismatch with CLASS_NAMES_38"

    interp, in_d, out_d = load_interpreter()
    print(f"TFLite input: {in_d['shape']} {in_d['dtype']} | "
          f"output: {out_d['shape']} {out_d['dtype']}")

    # 1. Original test images
    metrics_orig, probs, y_true, y_pred = evaluate_set(
        interp, in_d, out_d, paths, labels, tag="original")

    # 2. Robustness variants (same subset, augmented)
    variant_metrics = {}
    for vname in ["hflip", "rot15", "rot-15", "bright", "dark", "blur"]:
        var_paths_meta = []
        # Build augmented images in memory via temp files is wasteful; instead
        # evaluate directly on PIL objects.
        all_probs = []
        t0 = time.time()
        for start in range(0, len(paths), 32):
            chunk_paths = paths[start:start + 32]
            imgs = []
            for p in chunk_paths:
                pil = Image.open(p).convert("RGB")
                imgs.append(augment_variants(pil)[vname])
            probs_v = predict_batch(interp, in_d, out_d, imgs)
            all_probs.append(probs_v)
        pv = np.vstack(all_probs)
        yp = np.argmax(pv, axis=1)
        yt = labels[:len(yp)] if len(pv) == len(labels) else labels
        yt = np.array(labels[:len(paths)])
        variant_metrics[vname] = {
            "n_images": int(len(yt)),
            "accuracy": float(accuracy_score(yt, yp)),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "top3_accuracy": float(np.mean([
                yt[i] in np.argsort(pv[i])[-3:] for i in range(len(yt))])),
        }
        print(f"  variant {vname}: acc={variant_metrics[vname]['accuracy']*100:.2f}%")

    # Save deep confusion matrix + report
    cm = np.array(metrics_orig["confusion_matrix"])
    np.save("outputs/results/deep_confusion_matrix.npy", cm)

    plt.figure(figsize=(18, 16))
    sns.heatmap(cm, cmap="Blues", cbar=True, xticklabels=False, yticklabels=False)
    plt.title("MobileNetV2 TFLite - 38x38 Confusion Matrix (Real PlantVillage Test Images)",
              fontsize=15, fontweight="bold")
    plt.xlabel("Predicted Class Index"); plt.ylabel("True Class Index")
    plt.tight_layout()
    plt.savefig("outputs/visualizations/confusion_matrix_deep_38x38.png", dpi=300)
    plt.close()

    out = {
        "model": "plant_disease_model.tflite",
        "input_shape": list(in_d["shape"]),
        "input_dtype": str(in_d["dtype"]),
        "output_shape": list(out_d["shape"]),
        "output_dtype": str(out_d["dtype"]),
        "normalization": "pixel/255.0 -> [0,1] (verified empirically)",
        "class_order_source": "data/class_names.json (== CLASS_NAMES_38 sorted)",
        "eval_sample": f"{len(paths)} stratified images from locked 15% test split",
        "original_test": metrics_orig,
        "robustness_variants": variant_metrics,
    }
    def _json_default(o):
        if hasattr(o, "item"):
            return o.item()
        return str(o)

    with open("outputs/results/deep_model_evaluation.json", "w") as f:
        json.dump(out, f, indent=2, default=_json_default)

    # Merge into final_model_evaluation.csv (prepend the deep model row)
    csv_path = "outputs/results/final_model_evaluation.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame()
    deep_row = pd.DataFrame([{
        "Model": "MobileNetV2 TFLite (DEPLOYED DEEP CLASSIFIER)",
        "Task": "38-Class Deep Disease Classification",
        "Test Accuracy (%)": round(metrics_orig["accuracy"] * 100, 2),
        "Macro Precision": round(metrics_orig["macro_precision"], 4),
        "Macro Recall": round(metrics_orig["macro_recall"], 4),
        "Macro F1 Score": round(metrics_orig["macro_f1"], 4),
        "Weighted F1": round(metrics_orig["weighted_f1"], 4),
        "Top-3 Accuracy (%)": round(metrics_orig["top3_accuracy"] * 100, 2),
    }])
    df = pd.concat([deep_row, df], ignore_index=True)
    df.to_csv(csv_path, index=False)

    print("\nDeep model evaluation saved.")
    print(json.dumps({k: v for k, v in metrics_orig.items()
                      if k not in ("per_class_recall", "confusion_matrix",
                                   "classification_report")}, indent=2))


if __name__ == "__main__":
    main()
