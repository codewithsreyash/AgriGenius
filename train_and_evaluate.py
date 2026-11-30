"""
AgriGenius - Model Training, Benchmarking, and Evaluation Engine
================================================================
Trains classical ML models on REAL PlantVillage color images:
1. Decision Tree Classifier
2. Random Forest Classifier (Optimized)
3. Logistic Regression
4. K-Nearest Neighbours (KNN)
5. Support Vector Machine (SVM with RBF kernel & probabilities)
6. Gaussian Naive Bayes (GNB)
7. AdaBoost Classifier

Data pipeline (no synthetic data anywhere):
- Scans data/plantvillage/color/<Class_Name>/ for the 38 PlantVillage classes.
- Stratified 70:15:15 train/validation/test split over image paths (SEED=42).
- Extracts the same 29 handcrafted features used at inference time
  (modules/feature_extraction.py == notebook feature extractor).
- Train images are augmented (horizontal flip + brightness jitter) before
  feature extraction; validation and test images are never augmented.
- StandardScaler, LabelEncoder and NearestNeighbors are fitted ONLY on
  training data. The test set is untouched until final reporting.
- Model selection uses the validation split; the test split is evaluated
  once for the selected deployment model.

Also implements:
- NearestNeighbors unfamiliar image detector (99th percentile threshold)
- PCA, K-Means, Hierarchical and DBSCAN clustering (Unit 6 syllabus)
- Full evaluation artifacts: accuracy, macro P/R/F1, weighted F1,
  38-class confusion matrix, classification report, per-class recall,
  stratified CV results and top-3 accuracy.
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, silhouette_score,
    roc_curve, auc, precision_recall_curve
)
from sklearn.preprocessing import label_binarize

from modules.preprocessing import CLASS_NAMES_38, format_class_name
from modules.feature_extraction import extract_features, FEATURE_NAMES

SEED = 42
np.random.seed(SEED)

DATASET_DIR = os.path.join("data", "plantvillage", "color")
FEATURES_DIR = os.path.join("outputs", "features")
MANIFEST_PATH = os.path.join("outputs", "results", "dataset_manifest.json")

os.makedirs("models", exist_ok=True)
os.makedirs("outputs/visualizations", exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)
os.makedirs(FEATURES_DIR, exist_ok=True)

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------------
# Dataset manifest & stratified split
# ---------------------------------------------------------------------------

def build_dataset_manifest():
    """
    Walks DATASET_DIR and returns {class_name: [image_paths]}.
    Verifies that the on-disk class folders exactly match CLASS_NAMES_38.
    """
    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError(
            f"PlantVillage dataset not found at '{DATASET_DIR}'. "
            "Download the dataset (e.g. via download_plantvillage.py) before training."
        )

    manifest = {}
    for entry in sorted(os.listdir(DATASET_DIR)):
        class_dir = os.path.join(DATASET_DIR, entry)
        if not os.path.isdir(class_dir):
            continue
        images = [
            os.path.join(class_dir, f)
            for f in sorted(os.listdir(class_dir))
            if f.lower().endswith(IMAGE_EXTS)
        ]
        manifest[entry] = images

    disk_classes = set(manifest.keys())
    expected = set(CLASS_NAMES_38)
    missing = expected - disk_classes
    extra = disk_classes - expected
    if missing or extra:
        raise ValueError(
            f"Dataset class mismatch. Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(extra)}."
        )

    total = sum(len(v) for v in manifest.values())
    counts = {k: len(v) for k, v in manifest.items()}
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump({"dataset_dir": DATASET_DIR, "total_images": total,
                   "class_counts": counts}, f, indent=2)
    print(f"Dataset manifest: {total} images across {len(manifest)} classes "
          f"(saved to {MANIFEST_PATH})")
    return manifest


def stratified_path_split(manifest):
    """70:15:15 stratified split over image paths."""
    paths, labels = [], []
    class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES_38)}
    for cname in CLASS_NAMES_38:
        for p in manifest[cname]:
            paths.append(p)
            labels.append(class_to_idx[cname])
    labels = np.array(labels)

    p_train, p_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.30, random_state=SEED, stratify=labels)
    p_val, p_test, y_val, y_test = train_test_split(
        p_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

    print(f"Image splits -> Train: {len(p_train)}, Val: {len(p_val)}, "
          f"Test: {len(p_test)}")
    return p_train, p_val, p_test, np.array(y_train), np.array(y_val), np.array(y_test)


# ---------------------------------------------------------------------------
# Feature extraction (real images only, with train-time augmentation)
# ---------------------------------------------------------------------------

def extract_split_features_indexed(paths, labels, do_aug, tag):
    """Extracts 29-feature vectors for a split; caches to .npz."""
    cache = os.path.join(FEATURES_DIR, f"{tag}.npz")
    if os.path.exists(cache):
        data = np.load(cache, allow_pickle=False)
        print(f"Loaded cached features for {tag}: {data['X'].shape}")
        return data["X"], data["y"]

    from multiprocessing import Pool
    from modules.feature_worker import extract_worker as _extract_worker

    X_rows, y_rows = [], []
    t0 = time.time()
    tasks = [(i, p, do_aug) for i, p in enumerate(paths)]
    n_workers = min(6, max(2, (os.cpu_count() or 4)))
    with Pool(processes=n_workers) as pool:
        for i, (idx, feat_list) in enumerate(
                pool.imap_unordered(_extract_worker, tasks, chunksize=64)):
            for f in feat_list:
                X_rows.append(f)
                y_rows.append(labels[idx])
            if (i + 1) % 5000 == 0:
                print(f"  {tag}: {i+1}/{len(paths)} images "
                      f"({time.time()-t0:.0f}s)", flush=True)

    X = np.asarray(X_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.int64)
    np.savez_compressed(cache, X=X, y=y)
    print(f"  {tag}: extracted {X.shape[0]} feature vectors "
          f"({time.time()-t0:.0f}s), cached to {cache}")
    return X, y


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def train_and_benchmark():
    manifest = build_dataset_manifest()
    p_train, p_val, p_test, y_train, y_val, y_test = stratified_path_split(manifest)

    print("\n[1/6] Extracting 29 handcrafted features from real PlantVillage images...")
    X_train, ytr = extract_split_features_indexed(p_train, y_train, do_aug=True, tag="train_aug")
    X_val, yv = extract_split_features_indexed(p_val, y_val, do_aug=False, tag="val")
    X_test, yt = extract_split_features_indexed(p_test, y_test, do_aug=False, tag="test")

    # Sanity: every val/test image yielded exactly one feature vector, and
    # the label multiset matches the split labels (order differs because the
    # process pool completes out of order; X and y stay aligned row-wise).
    assert len(X_val) == len(p_val) and len(X_test) == len(p_test)
    assert np.array_equal(np.sort(yv), np.sort(y_val))
    assert np.array_equal(np.sort(yt), np.sort(y_test))
    assert X_train.shape[1] == 29 and X_val.shape[1] == 29 and X_test.shape[1] == 29

    # CLASS_NAMES_38 is already in sorted order, identical to the encoder's
    # classes_, so raw indices map 1:1 to encoded labels. We still pass every
    # label through the encoder to guarantee the mapping.
    label_encoder = LabelEncoder()
    label_encoder.fit(CLASS_NAMES_38)
    y_train_e = label_encoder.transform([CLASS_NAMES_38[i] for i in ytr])
    y_val_e = label_encoder.transform([CLASS_NAMES_38[i] for i in yv])
    y_test_e = label_encoder.transform([CLASS_NAMES_38[i] for i in yt])
    le_classes = list(label_encoder.classes_)

    # StandardScaler fitted STRICTLY on training data (no leakage)
    feature_scaler = StandardScaler()
    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_val_scaled = feature_scaler.transform(X_val)
    X_test_scaled = feature_scaler.transform(X_test)

    # Nearest Neighbors unfamiliar-image detector (threshold from validation)
    nearest_model = NearestNeighbors(n_neighbors=1, metric="euclidean", n_jobs=-1)
    nearest_model.fit(X_train_scaled)
    val_distances, _ = nearest_model.kneighbors(X_val_scaled)
    distance_threshold = float(np.percentile(val_distances[:, 0], 99))
    print(f"NN distance threshold (99th pct of validation): {distance_threshold:.4f}")

    # Model zoo — selection metric computed on VALIDATION split only
    scaled_names = {"Logistic Regression", "K-Nearest Neighbours", "Support Vector Machine"}
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED,
                                                 class_weight="balanced_subsample", n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED, solver="lbfgs"),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=SEED),
        "Gaussian Naive Bayes": GaussianNB(),
        "AdaBoost": AdaBoostClassifier(n_estimators=50, random_state=SEED)
    }

    results = []
    trained_models = {}
    val_metrics = {}

    # SVM (RBF) scales poorly; cap its training rows via a stratified
    # subsample so the full benchmark completes in reasonable time.
    SVM_MAX_TRAIN = 30000
    svm_sub_idx = None
    if len(X_train) > SVM_MAX_TRAIN:
        rng = np.random.RandomState(SEED)
        svm_sub_idx = []
        for c in range(len(le_classes)):
            idxs = np.where(y_train_e == c)[0]
            take = min(len(idxs), max(50, int(SVM_MAX_TRAIN * len(idxs) / len(y_train_e))))
            svm_sub_idx.extend(rng.choice(idxs, take, replace=False).tolist())
        svm_sub_idx = np.array(sorted(svm_sub_idx))
        print(f"SVM training subsample: {len(svm_sub_idx)} rows "
              f"(stratified, full data used by all other models)")

    print("\n[2/6] Training models and selecting on the VALIDATION split...")
    for name, model in models.items():
        t0 = time.time()
        if name == "Support Vector Machine" and svm_sub_idx is not None:
            model.fit(X_train_scaled[svm_sub_idx], y_train_e[svm_sub_idx])
            y_val_pred = model.predict(X_val_scaled)
        elif name in scaled_names:
            model.fit(X_train_scaled, y_train_e)
            y_val_pred = model.predict(X_val_scaled)
        else:
            model.fit(X_train, y_train_e)
            y_val_pred = model.predict(X_val)
        train_time = time.time() - t0

        acc = accuracy_score(y_val_e, y_val_pred)
        prec = precision_score(y_val_e, y_val_pred, average="macro", zero_division=0)
        rec = recall_score(y_val_e, y_val_pred, average="macro", zero_division=0)
        f1m = f1_score(y_val_e, y_val_pred, average="macro", zero_division=0)
        f1w = f1_score(y_val_e, y_val_pred, average="weighted", zero_division=0)
        val_metrics[name] = {"accuracy": acc, "macro_f1": f1m}

        trained_models[name] = model
        results.append({
            "Model": name,
            "Val Accuracy": round(acc * 100, 2),
            "Val Macro Precision": round(prec, 4),
            "Val Macro Recall": round(rec, 4),
            "Val Macro F1": round(f1m, 4),
            "Val Weighted F1": round(f1w, 4),
            "Training Time (s)": round(train_time, 2)
        })
        print(f"  {name:25s} | Val Acc: {acc*100:5.2f}% | Val Macro F1: {f1m:.4f} | {train_time:.1f}s")

    comparison_df = pd.DataFrame(results)
    comparison_df.sort_values(by="Val Macro F1", ascending=False, inplace=True)
    comparison_df.to_csv("outputs/results/model_comparison.csv", index=False)
    print("\nSaved outputs/results/model_comparison.csv (validation metrics)")

    # Select deployment model = best validation macro F1
    best_name = comparison_df.iloc[0]["Model"]
    deploy_model = trained_models[best_name]
    deploy_scaled = best_name in scaled_names
    print(f"\nSelected deployment model: {best_name} (val macro F1 "
          f"{val_metrics[best_name]['macro_f1']:.4f})")

    # Stratified CV on the selected model (train split only). For SVM we
    # reuse the same stratified subsample it was trained on.
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    if best_name == "Support Vector Machine" and svm_sub_idx is not None:
        cv_X = X_train_scaled[svm_sub_idx]
        cv_y = y_train_e[svm_sub_idx]
    else:
        cv_X = X_train_scaled if deploy_scaled else X_train
        cv_y = y_train_e
    cv_scores = cross_val_score(deploy_model, cv_X, cv_y, cv=skf, scoring="accuracy")
    print(f"Stratified 3-Fold CV Accuracy: "
          f"{cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%")
    cv_df = pd.DataFrame({
        "Fold": [f"Fold {i+1}" for i in range(len(cv_scores))],
        "Accuracy (%)": [round(s * 100, 2) for s in cv_scores]
    })
    cv_df.loc[len(cv_df)] = ["Mean +/- Std",
                             f"{cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%"]
    cv_df.to_csv("outputs/results/kfold_cv_results.csv", index=False)

    # ONE-TIME test evaluation of the selected model
    print("\n[3/6] Final TEST evaluation of selected model (test split untouched until now)...")
    if deploy_scaled:
        y_test_pred = deploy_model.predict(X_test_scaled)
        y_test_prob = deploy_model.predict_proba(X_test_scaled)
    else:
        y_test_pred = deploy_model.predict(X_test)
        y_test_prob = deploy_model.predict_proba(X_test)

    test_acc = accuracy_score(y_test_e, y_test_pred)
    test_prec = precision_score(y_test_e, y_test_pred, average="macro", zero_division=0)
    test_rec = recall_score(y_test_e, y_test_pred, average="macro", zero_division=0)
    test_f1m = f1_score(y_test_e, y_test_pred, average="macro", zero_division=0)
    test_f1w = f1_score(y_test_e, y_test_pred, average="weighted", zero_division=0)
    # Top-3 accuracy
    top3_idx = np.argsort(y_test_prob, axis=1)[:, -3:]
    top3_acc = float(np.mean([y_test_e[i] in top3_idx[i] for i in range(len(y_test_e))]))
    per_class_recall = recall_score(y_test_e, y_test_pred, average=None, zero_division=0)

    print(f"TEST -> Acc: {test_acc*100:.2f}% | Macro P: {test_prec:.4f} | "
          f"Macro R: {test_rec:.4f} | Macro F1: {test_f1m:.4f} | "
          f"Weighted F1: {test_f1w:.4f} | Top-3: {top3_acc*100:.2f}%")

    # Confusion matrix + classification report + per-class recall
    cm = confusion_matrix(y_test_e, y_test_pred)
    np.save("outputs/results/confusion_matrix.npy", cm)
    report_dict = classification_report(
        y_test_e, y_test_pred, target_names=le_classes,
        output_dict=True, zero_division=0)
    pd.DataFrame(report_dict).transpose().to_csv(
        "outputs/reports/rf_classification_report.csv")
    pd.DataFrame({
        "class_name": le_classes,
        "recall": per_class_recall,
        "support": np.bincount(y_test_e, minlength=len(le_classes))
    }).to_csv("outputs/results/per_class_recall.csv", index=False)

    # Save deployment pipeline (scaler/encoder/NN + selected model)
    CONFIDENCE_THRESHOLD = 0.60
    pipeline = {
        "model_name": best_name,
        "model": deploy_model,
        "uses_scaled_features": deploy_scaled,
        "feature_scaler": feature_scaler,
        "nearest_model": nearest_model,
        "label_encoder": label_encoder,
        "distance_threshold": distance_threshold,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "feature_names": FEATURE_NAMES,
        "class_names": CLASS_NAMES_38,
        "dataset": "PlantVillage Color (real images)",
        "test_metrics": {
            "accuracy": float(test_acc),
            "macro_precision": float(test_prec),
            "macro_recall": float(test_rec),
            "macro_f1": float(test_f1m),
            "weighted_f1": float(test_f1w),
            "top3_accuracy": top3_acc,
            "cv_mean_accuracy": float(cv_scores.mean()),
            "cv_std_accuracy": float(cv_scores.std()),
        }
    }
    joblib.dump(pipeline, "models/disease_pipeline_optimized.pkl", compress=3)
    print(f"Saved models/disease_pipeline_optimized.pkl (model={best_name})")

    # Slim deployment artifact: only what runtime inference needs
    # (NN unfamiliar-guard + scaler + thresholds), small enough for git hosting.
    slim = {k: pipeline[k] for k in
            ["nearest_model", "feature_scaler", "distance_threshold",
             "label_encoder", "feature_names", "class_names", "test_metrics",
             "model_name"] if k in pipeline}
    joblib.dump(slim, "models/inference_artifacts.pkl", compress=3)
    print("Saved models/inference_artifacts.pkl (slim inference artifact)")

    joblib.dump(trained_models["Decision Tree"], "models/decision_tree_model.pkl", compress=3)
    joblib.dump(trained_models["Support Vector Machine"], "models/svm_model.pkl", compress=3)

    # Final evaluation summary (classical models only; deep model metrics
    # are merged in separately by eval_deep_model.py)
    eval_rows = []
    for name, task in [
        (best_name, "38-Class Handcrafted Feature Classifier (DEPLOYED BASELINE)"),
        ("Decision Tree", "38-Class Baseline Tree"),
        ("Support Vector Machine", "38-Class Kernel Machine"),
    ]:
        m = trained_models[name]
        Xin = X_test_scaled if name in scaled_names else X_test
        yp = m.predict(Xin)
        yprob = m.predict_proba(Xin)
        t3 = np.argsort(yprob, axis=1)[:, -3:]
        eval_rows.append({
            "Model": name,
            "Task": task,
            "Test Accuracy (%)": round(accuracy_score(y_test_e, yp) * 100, 2),
            "Macro Precision": round(precision_score(y_test_e, yp, average="macro", zero_division=0), 4),
            "Macro Recall": round(recall_score(y_test_e, yp, average="macro", zero_division=0), 4),
            "Macro F1 Score": round(f1_score(y_test_e, yp, average="macro", zero_division=0), 4),
            "Weighted F1": round(f1_score(y_test_e, yp, average="weighted", zero_division=0), 4),
            "Top-3 Accuracy (%)": round(float(np.mean(
                [y_test_e[i] in t3[i] for i in range(len(y_test_e))])) * 100, 2),
        })
    eval_summary = pd.DataFrame(eval_rows)
    eval_summary.to_csv("outputs/results/final_model_evaluation.csv", index=False)

    # ---- Visualizations (selected model on real test predictions) ----
    print("\n[4/6] Generating evaluation graphs...")
    plt.figure(figsize=(18, 16))
    sns.heatmap(cm, cmap="Blues", cbar=True, xticklabels=False, yticklabels=False)
    plt.title(f"AgriGenius {best_name} - 38x38 Confusion Matrix (Real PlantVillage Test Split)",
              fontsize=16, fontweight="bold")
    plt.xlabel("Predicted Class Index"); plt.ylabel("True Class Index")
    plt.tight_layout()
    plt.savefig("outputs/visualizations/confusion_matrix_38x38.png", dpi=300)
    plt.close()

    cm_off = cm.copy(); np.fill_diagonal(cm_off, 0)
    top_idx = np.argsort(cm_off.sum(axis=1))[-10:]
    sub_cm = cm[np.ix_(top_idx, top_idx)]
    sub_labels = [le_classes[i].split("___")[-1][:20] for i in top_idx]
    plt.figure(figsize=(10, 8))
    sns.heatmap(sub_cm, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=sub_labels, yticklabels=sub_labels)
    plt.title("Top 10 Most Confused Disease Categories", fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    plt.savefig("outputs/visualizations/confusion_matrix_top10.png", dpi=300)
    plt.close()

    # Benchmark bar chart (validation metrics for all models)
    plt.figure(figsize=(12, 6))
    x = np.arange(len(comparison_df))
    width = 0.35
    plt.bar(x - width/2, comparison_df["Val Accuracy"], width,
            label="Validation Accuracy (%)", color="#2e7d32")
    plt.bar(x + width/2, comparison_df["Val Macro F1"] * 100, width,
            label="Validation Macro F1 (*100)", color="#81c784")
    plt.ylabel("Score (%)"); plt.title("Model Benchmarking on Real PlantVillage Features", fontsize=14, fontweight="bold")
    plt.xticks(x, comparison_df["Model"], rotation=30, ha="right")
    plt.legend(); plt.grid(axis="y", linestyle="--", alpha=0.5); plt.tight_layout()
    plt.savefig("outputs/visualizations/model_benchmark_comparison.png", dpi=300)
    plt.close()

    # Per-class F1
    class_f1s = [report_dict[c]["f1-score"] for c in le_classes]
    plt.figure(figsize=(16, 6))
    short_names = [c.replace("___", " - ")[:22] for c in le_classes]
    colors = ["#388e3c" if "healthy" in c.lower() else "#d32f2f" for c in le_classes]
    plt.bar(range(len(le_classes)), class_f1s, color=colors)
    plt.axhline(np.mean(class_f1s), color="blue", linestyle="--",
                label=f"Mean F1 ({np.mean(class_f1s):.2f})")
    plt.title("Per-Class F1-Score (Green = Healthy, Red = Diseased)", fontsize=14, fontweight="bold")
    plt.xlabel("Plant Disease Categories"); plt.ylabel("F1 Score")
    plt.xticks(range(len(le_classes)), short_names, rotation=90, fontsize=8)
    plt.legend(); plt.grid(axis="y", linestyle="--", alpha=0.4); plt.tight_layout()
    plt.savefig("outputs/visualizations/per_class_f1_scores.png", dpi=300)
    plt.close()

    # Feature importance (RF if it is deploy model else DT)
    fi_model = trained_models.get("Random Forest", deploy_model)
    importances = fi_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    plt.figure(figsize=(10, 6))
    plt.barh(range(15), importances[indices][::-1], color="#43a047")
    plt.yticks(range(15), [FEATURE_NAMES[i] for i in indices][::-1])
    plt.xlabel("Mean Decrease in Impurity"); plt.title("Top 15 Feature Importance", fontsize=13, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.5); plt.tight_layout()
    plt.savefig("outputs/visualizations/feature_importance_top15.png", dpi=300)
    plt.close()

    # ROC / PR curves on test probabilities of selected model
    y_test_bin = label_binarize(y_test_e, classes=list(range(len(le_classes))))
    sample_classes = [0, 3, 8, 20, 21, 37]
    plt.figure(figsize=(9, 7))
    for cls_idx in sample_classes:
        fpr, tpr, _ = roc_curve(y_test_bin[:, cls_idx], y_test_prob[:, cls_idx])
        plt.plot(fpr, tpr, label=f"{le_classes[cls_idx].split('___')[-1][:18]} (AUC={auc(fpr,tpr):.2f})")
    plt.plot([0, 1], [0, 1], "k--", label="Chance")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("One-vs-Rest ROC-AUC Curves", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right"); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig("outputs/visualizations/roc_auc_curves.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9, 7))
    for cls_idx in sample_classes:
        p_c, r_c, _ = precision_recall_curve(y_test_bin[:, cls_idx], y_test_prob[:, cls_idx])
        plt.plot(r_c, p_c, label=f"{le_classes[cls_idx].split('___')[-1][:18]}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall Curves (Multi-class OvR)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower left"); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig("outputs/visualizations/precision_recall_curves.png", dpi=300)
    plt.close()

    # PCA + clustering (Unit 6) on train features
    print("\n[5/6] PCA & unsupervised clustering...")
    pca = PCA(n_components=10, random_state=SEED)
    X_pca = pca.fit_transform(X_train_scaled)
    explained = pca.explained_variance_ratio_
    cum = np.cumsum(explained)
    pd.DataFrame({
        "Principal Component": [f"PC{i+1}" for i in range(10)],
        "Explained Variance Ratio": [round(v, 4) for v in explained],
        "Cumulative Variance Ratio": [round(c, 4) for c in cum]
    }).to_csv("outputs/results/pca_explained_variance.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), cum * 100, marker="o", color="#1b5e20", linewidth=2)
    plt.bar(range(1, 11), explained * 100, alpha=0.5, color="#81c784")
    plt.axhline(80, color="red", linestyle="--", label="80% Threshold")
    plt.xlabel("Principal Component"); plt.ylabel("Explained Variance (%)")
    plt.title("PCA Cumulative Explained Variance", fontsize=13, fontweight="bold")
    plt.xticks(range(1, 11)); plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig("outputs/visualizations/pca_cumulative_variance.png", dpi=300)
    plt.close()

    plt.figure(figsize=(9, 7))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_train_e, cmap="tab20", alpha=0.7, s=10)
    plt.xlabel(f"PC1 ({explained[0]*100:.1f}%)"); plt.ylabel(f"PC2 ({explained[1]*100:.1f}%)")
    plt.title("2D PCA Projection of 29 Leaf Features", fontsize=13, fontweight="bold")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig("outputs/visualizations/pca_2d_scatter.png", dpi=300)
    plt.close()

    kmeans = KMeans(n_clusters=6, random_state=SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(X_train_scaled)
    sil = silhouette_score(X_train_scaled, cluster_labels)
    inertias = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=5).fit(X_train_scaled)
        inertias.append(km.inertia_)
    plt.figure(figsize=(8, 5))
    plt.plot(range(2, 11), inertias, marker="s", color="#e65100", linewidth=2)
    plt.xlabel("k"); plt.ylabel("Inertia"); plt.title("K-Means Elbow Method", fontsize=13, fontweight="bold")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig("outputs/visualizations/kmeans_elbow_curve.png", dpi=300)
    plt.close()

    sub_idx = np.random.choice(len(X_train_scaled), size=min(100, len(X_train_scaled)), replace=False)
    agg = AgglomerativeClustering(n_clusters=5).fit(X_train_scaled[sub_idx])
    dbscan = DBSCAN(eps=2.5, min_samples=5).fit(X_train_scaled)
    n_db = len(set(dbscan.labels_)) - (1 if -1 in dbscan.labels_ else 0)
    n_noise = list(dbscan.labels_).count(-1)

    pd.DataFrame({
        "Algorithm": ["K-Means (k=6)", "Hierarchical Agglomerative (k=5)", "DBSCAN (eps=2.5)"],
        "Clusters Identified": [6, 5, n_db],
        "Quality": [round(sil, 4), "Ward linkage", f"{n_noise} noise points"],
        "Description": ["Color-texture centroid partitioning",
                        "Bottom-up morphological grouping",
                        "Density-based outlier isolation"]
    }).to_csv("outputs/results/clustering_evaluation.csv", index=False)

    joblib.dump({"pca": pca, "kmeans": kmeans, "scaler": feature_scaler},
                "models/unsupervised_models.pkl", compress=3)

    # Dataset distribution chart from the real manifest
    counts = pd.Series({c: len(manifest[c]) for c in CLASS_NAMES_38})
    plt.figure(figsize=(16, 6))
    plt.bar(range(38), counts.values, color="#2e7d32")
    plt.xticks(range(38), [c.replace("___", " - ")[:20] for c in CLASS_NAMES_38],
               rotation=90, fontsize=7)
    plt.ylabel("Image Count"); plt.title("PlantVillage Color Dataset - Class Distribution (54,305 images)",
                                        fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/visualizations/dataset_class_distribution_original.png", dpi=200)
    plt.close()

    print("\n[6/6] Training and evaluation complete on REAL PlantVillage data.")
    print(f"Artifacts: pipeline={best_name}, test_acc={test_acc*100:.2f}%, "
          f"macro_f1={test_f1m:.4f}, top3={top3_acc*100:.2f}%")


if __name__ == "__main__":
    train_and_benchmark()
