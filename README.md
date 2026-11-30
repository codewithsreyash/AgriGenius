# AgriGenius — Explainable AI-Based Plant Disease Detection and Agricultural Decision Support System

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-2e7d32.svg)](https://www.python.org/)
[![Framework-Streamlit](https://img.shields.io/badge/UI-Streamlit-43a047.svg)](https://streamlit.io/)
[![Framework-Gradio](https://img.shields.io/badge/UI-Gradio-ff9800.svg)](https://www.gradio.app/)
[![ML-Scikit--Learn](https://img.shields.io/badge/ML-Scikit--Learn-1b5e20.svg)](https://scikit-learn.org/)
[![Status-Practical_Exam_Ready](https://img.shields.io/badge/Exam-Practical_2026_Ready-success.svg)]()

> **Academic Project Submission for AI/ML Practical Examination 2026**  
> *Transforming agricultural image processing into a dual-stage, explainable, and production-ready decision support application.*

---

## 🌾 1. Project Overview & Problem Statement

### 1.1 Problem Statement
Foliar plant diseases devastate crop yields and pose severe risks to global food security. Traditional agricultural diagnosis depends heavily on manual human inspection by plant pathologists, which is labor-intensive, geographically constrained, and prone to diagnostic subjectivity. While standard deep learning approaches achieve high laboratory benchmark scores, they often fail in real-world deployment because:
1. They act as "black boxes" lacking human-understandable biological rationale.
2. They indiscriminately predict plant diseases even when presented with non-agricultural imagery (e.g., cars, faces, backgrounds).
3. They exhibit overconfidence on novel or out-of-distribution leaf samples without expressing uncertainty.

### 1.2 AgriGenius Solution
**AgriGenius** resolves these vulnerabilities through a **dual-stage, explainable, multi-algorithmic architecture**:
- **Stage 1 (Input Verification Guard):** Pretrained **MobileNetV2** verifies image authenticity, rejecting non-leaf imagery before any disease inference occurs.
- **Stage 2 (Explainable Feature Engineering):** Extracts **29 handcrafted features**:
  - **24 RGB Normalized Histogram Features** (8 bins/channel tracking chlorophyll breakdown, chlorosis, and necrotic pigmentation).
  - **5 Gray-Level Co-occurrence Matrix (GLCM) Texture Features** (Contrast, Dissimilarity, Homogeneity, Energy, and Correlation capturing cellular degradation).
- **Stage 3 (Safe Classification & Uncertainty Estimation):** **Random Forest Classifier (100 estimators)** coupled with a **Nearest-Neighbor Outlier Detector** (Euclidean distance threshold) and **Confidence Thresholding (<60%)**.
- **Stage 4 (Rule-Based Expert System):** Forward-chaining expert system translating predictions into actionable cultural, biological, and extension officer escalation protocols.
- **Unit 2 Heuristic AI Search:** Educational **A\* pathfinding** demonstrating agricultural logistics navigation ($f(n) = g(n) + h(n)$).

---

## 🏗️ 2. Project Architecture & Directory Structure

```text
aiml/
│
├── app.py                             # Main Streamlit Application Entrypoint
├── gradio_app.py                      # Companion Gradio Application
├── train_and_evaluate.py              # ML Benchmark, Training & Graph Generation Engine
├── requirements.txt                   # Production Python Dependencies
├── README.md                          # Comprehensive Practical & Viva Manual
│
├── pages/                             # 9 Dedicated Application Pages
│   ├── dashboard.py                   # Page 1: Home Dashboard & Executive Metrics
│   ├── disease_detection.py           # Page 2: Live Dual-Stage Diagnostic Center
│   ├── model_comparison.py            # Page 3: 7-Algorithm Benchmark Table & Charts
│   ├── dataset_analysis.py            # Page 4: PlantVillage 54,305 Image Analytics
│   ├── model_evaluation.py            # Page 5: 38x38 Confusion Matrix, ROC & PR Curves
│   ├── unsupervised_learning.py       # Page 6: PCA, K-Means, Hierarchical, DBSCAN
│   ├── expert_system.py               # Page 7: Agricultural Rule-Based Decision Support
│   ├── prediction_history.py          # Page 8: Persistent SQLite Audit Log
│   └── ai_search_demo.py              # Page 9: Unit 2 A* Heuristic Search Simulation
│
├── modules/                           # Reusable Modular Engineering
│   ├── preprocessing.py               # Corruption Checks, Normalization, Label Mapping
│   ├── feature_extraction.py          # 29 Color (24) + GLCM Texture (5) Extractor
│   ├── prediction.py                  # Integrated Dual-Stage Prediction Engine
│   ├── evaluation.py                  # Metrics, Confusion Matrix, ROC-AUC, PR Curves
│   ├── pca_analysis.py                # PCA Transformations, Variance, Loadings
│   ├── clustering.py                  # K-Means Elbow, Hierarchical, DBSCAN
│   ├── feature_importance.py          # Random Forest MDI & Agronomic Explanations
│   ├── expert_rules.py                # Rule-Based Forward Chaining Engine
│   ├── database.py                    # SQLite Database Schema & Persistence
│   └── ai_search.py                   # A* Graph Search Engine
│
├── models/                            # Serialized Model Artifacts
│   ├── disease_pipeline_optimized.pkl # Joblib Compressed (Level 3) Full Pipeline
│   ├── leaf_validator.pkl             # Leaf / Non-Leaf Verification Engine
│   ├── decision_tree_model.pkl        # Baseline Decision Tree Artifact
│   ├── svm_model.pkl                  # Support Vector Machine (RBF) Artifact
│   └── unsupervised_models.pkl        # Fitted PCA & K-Means Objects
│
├── data/                              # Verified Databases & Test Samples
│   ├── disease_information.json       # 38-Class Biological Dossier
│   ├── treatment_database.json        # 38-Class IPM & Prevention Protocols
│   ├── prediction_history.db          # SQLite Database File
│   └── test_samples/                  # 14 Real Verification Leaf & Non-Leaf Images
│
├── outputs/                           # Generated Evaluation & Publication Artifacts
│   ├── visualizations/                # High-Resolution ML Examination Graphs
│   ├── results/                       # Model Comparison & K-Fold CSVs
│   └── reports/                       # Full Per-Class Classification Reports
│
└── notebooks/                         # Preserved Notebooks
    ├── AgriGenius_AI_ML_Practical_2026.ipynb     # Uploaded Practical Notebook
    ├── AgriGenius_AI_ML_Practical_2026_ORIGINAL_BACKUP.ipynb # Untouched Backup
    └── AgriGenius_AI_ML_Project_Reference.ipynb  # Deep Learning Reference Notebook
```

---

## ⚡ 3. How to Run the Application Locally

### 3.1 Prerequisites
- Python 3.9, 3.10, 3.11, or 3.12 installed.
- Ensure the terminal is in the project directory: `c:\Users\sreyash\Downloads\aiml`.

### 3.2 Launch the Primary Streamlit Dashboard (Recommended)
Run the following single command in PowerShell / Command Prompt:
```bash
streamlit run app.py
```
*The interactive dashboard will automatically open in your default browser at `http://localhost:8501`.*

### 3.3 Launch the Companion Gradio Interface
If the examiner requests the Gradio deployment from the original notebook:
```bash
python gradio_app.py
```
*Available at `http://127.0.0.1:7860`.*

---

## 🎯 4. Practical Demonstration Guide (Step-by-Step for Tomorrow)

When presenting to your external examiner, follow this 5-minute structured sequence:

| Step | Action | What to Demonstrate & Explain to Examiner |
| :--- | :--- | :--- |
| **1** | Open **Home Dashboard** | Highlight the **54,305 PlantVillage images**, **38 classes**, **14 crops**, and the measured **89.69% MobileNetV2 TFLite test accuracy** (Random Forest baseline: 80.67%). Show the system architecture card. |
| **2** | Open **Plant Disease Detection** | **Test 1 (Leaf Success):** Select `sample_apple_scab.jpg` from the built-in dropdown. Show that Stage 1 passes (`Foliage verified`), 29 features extract, and the TFLite model predicts `Apple — Apple Scab` with top-3 probabilities and expert IPM recommendations. |
| **3** | Test **Non-Leaf Rejection** | **Test 2 (Safety Guard):** Select `sample_non_leaf_object.jpg` or `sample_non_leaf_pattern.jpg`. Show that Stage 1 **blocks the image** (`❌ NON-LEAF IMAGE DETECTED`), explaining that AgriGenius protects farmers against false predictions. |
| **4** | Open **Model Performance** | Show the **7-Algorithm Comparison Table** (validation-split metrics). Explain why Random Forest outperforms single Decision Tree (79.54% vs 54.25% val accuracy). Point out that all scalers were fitted strictly on training data to avoid data leakage. Show the **3-Fold CV Mean (84.44% ± 0.12%)**. |
| **5** | Open **Model Evaluation** | Show the **38x38 Confusion Matrix**, the **Top-10 Confused Classes Sub-Matrix**, the **ROC-AUC Curves**, and the **Top 15 Feature Importances** (showing that Green channel bins and GLCM contrast drive classification). |
| **6** | Open **PCA & Unsupervised** | Explain **Unit 6 Syllabus Alignment**: Scree plot proves 5 PCs capture 75% variance; K-Means elbow curve ($k=5$) naturally groups leaves by lesion types without using ground truth labels. |
| **7** | Open **Expert System** | Demonstrate **Unit 1 Forward Chaining**: adjust the simulated confidence slider to show how Rule 6 triggers a warning for low-confidence predictions. |
| **8** | Open **AI Search Demo** | Demonstrate **Unit 2 A\* Search**: change the agricultural obstacle scenario and show how $f(n) = g(n) + h(n)$ with Manhattan distance finds the optimal path to the Krishi Vigyan Kendra (KVK). |

---

## 📊 5. Empirical Results & Algorithm Comparison

### 5.1 Deep Classifier (Deployed) — MobileNetV2 TFLite
Evaluated on a stratified sample ($N = 1{,}503$) of the locked 15% test split ($SEED = 42$), plus augmentation robustness:

| Metric | Value |
| :--- | :---: |
| Test Accuracy | **89.69%** |
| Macro Precision | 0.9177 |
| Macro Recall | 0.8927 |
| Macro F1 | 0.8943 |
| Weighted F1 | 0.8967 |
| Top-3 Accuracy | **99.14%** |
| hflip / bright / dark / blur / ±15° rot | 88.6% / 93.7% / 80.3% / 77.9% / ~70% |

*Note: rotation robustness is limited because PlantVillage leaves are near-frontal; real-world rotated field photos will degrade — flagged as a known limitation.*

### 5.2 Classical Baseline — 29 Handcrafted Features
Validation-split benchmark ($N_{val} = 8{,}146$); test split ($N_{test} = 8{,}146$) evaluated once for the selected model:

| Machine Learning Model | Val Accuracy (%) | Val Macro F1 | Test Accuracy (%) | Test Macro F1 | Top-3 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (200 trees, deployed baseline)** | **79.54** | **0.7357** | **80.67** | **0.7480** | **93.00** |
| K-Nearest Neighbours ($k=5$) | 75.77 | 0.6860 | — | — | — |
| Support Vector Machine (RBF, 30k stratified subsample) | 75.73 | 0.6603 | 75.99 | 0.6659 | 92.34 |
| Logistic Regression | 63.00 | 0.5357 | — | — | — |
| Decision Tree | 54.25 | 0.4733 | 55.88 | 0.4918 | 57.30 |
| Gaussian Naive Bayes | 34.97 | 0.2811 | — | — | — |
| AdaBoost | 21.90 | 0.0742 | — | — | — |

*3-Fold stratified CV on Random Forest: **84.44% ± 0.12%**.*

### 5.3 Leaf / Non-Leaf Validator
- **Architecture:** MobileNetV2 (ImageNet, frozen) + GlobalAveragePooling2D + Dropout + sigmoid head — identical to the notebook recipe.
- **Training data:** real PlantVillage leaves vs CIFAR-10 non-botanical objects.
- **Held-out test accuracy:** **100.0%** (leaf precision/recall/F1 = 1.00; non-leaf = 1.00 on $N = 3{,}209$).

---

## 🎓 6. Important Viva Questions & Model Answers

### Q1: Why did you extract 29 handcrafted features instead of passing raw pixels to an end-to-end CNN?
**Answer:** Handcrafted features provide **direct explainability, lower compute footprint, and rapid inference on edge devices**. The 24 RGB histogram bins directly quantify biological chlorophyll degradation and necrotic lesion pigmentation, while the 5 GLCM texture metrics quantify tissue ulceration, pustular roughing, and surface uniformity. In contrast to a 20-million parameter black-box CNN, an agronomist can inspect exactly why the Random Forest made its prediction.

### Q2: Why is Random Forest superior to a single Decision Tree for plant pathology?
**Answer:** A single Decision Tree creates orthogonal axis-aligned splits that are highly sensitive to small variations in leaf illumination and background noise, leading to high variance and overfitting (55.88% test accuracy). Random Forest employs **Bootstrap Aggregation (Bagging)** and **random feature subspace sampling** across 200 trees, reducing variance and achieving 80.67% test accuracy (macro F1 0.748) with a stable 3-Fold cross-validation of 84.44% ± 0.12%.

### Q3: How does your system detect unfamiliar or out-of-distribution leaf images?
**Answer:** We fit a `NearestNeighbors(n_neighbors=1, metric='euclidean')` model on the scaled 29-dimensional training feature vectors. During inference, the Euclidean distance from the input leaf to its nearest training neighbor is calculated. If this distance exceeds the **99th percentile validation threshold ($\approx 2.27$)**, the system raises an **Unfamiliar Image Warning**, alerting the user that the leaf differs fundamentally from the training distribution.

### Q4: Why did you use Macro F1-score instead of standard Accuracy?
**Answer:** The PlantVillage Color dataset has severe class imbalance, spanning from **5,507 images** (`Orange Citrus Greening`) to **152 images** (`Potato Healthy`). Standard accuracy is biased toward majority classes. **Macro F1-score computes the harmonic mean of precision and recall independently for each class and averages them equally**, ensuring that minority pathologies are evaluated with equal rigor.

### Q5: How does your Agricultural Expert System relate to Unit 1 of the AIML theory syllabus?
**Answer:** Unit 1 covers **Knowledge Representation and Rule-Based Reasoning**. AgriGenius separates declarative domain knowledge (stored in JSON covering pathogens, symptoms, and IPM recommendations) from the procedural reasoning engine. It implements **Forward Chaining**: dynamic input facts (predicted disease, confidence score, pathogen type) trigger production rules ($IF \dots THEN \dots$) to infer irrigation protocols, sanitation measures, and expert escalation criteria.

### Q6: How does the A\* Search demonstration relate to Unit 2?
**Answer:** Unit 2 covers **Informed (Heuristic) Search Strategies**. A\* evaluates nodes using $f(n) = g(n) + h(n)$, where $g(n)$ is the exact cost from the start state (Farmer's field) and $h(n)$ is an admissible heuristic (Manhattan distance $|x_1 - x_2| + |y_1 - y_2|$) to the goal (Krishi Vigyan Kendra). Because Manhattan distance never overestimates true grid movement cost, A\* is guaranteed to find the optimal path while exploring significantly fewer nodes than uninformed breadth-first search.

---

## 📝 7. Comprehensive Audit of Changes & Improvements

| Component | In Original Notebook (`.ipynb`) | In Upgraded AgriGenius Application | Improvement & Justification |
| :--- | :--- | :--- | :--- |
| **User Interface** | Single-page Gradio script inside Colab | **Full 9-Page Streamlit Suite + Gradio** | Professional green-and-white agricultural theme with executive dashboard, analytics, and history. |
| **Model Verification** | Manual print statements in cells | **Automated Dual-Stage Pipeline** | MobileNetV2 filter automatically guards the Random Forest from non-leaf images. |
| **Algorithm Breadth** | Only Decision Tree & Random Forest | **7 Evaluated ML Algorithms** | Added Logistic Regression, KNN, SVM (RBF), Gaussian Naive Bayes, and AdaBoost. |
| **Data Leakage Guard** | Basic script splitting | **Strict Training-Only Transformations** | Preprocessing scalers and distance estimators are fitted strictly on training data (`SEED=42`). |
| **Persistence** | Discarded upon Colab session termination | **SQLite Database (`prediction_history.db`)** | Full diagnosis audit trail with timestamps, confidence scores, and CSV export. |
| **Decision Support** | Text observations only | **Rule-Based Expert System (Unit 1)** | Dynamic forward-chaining engine matching facts against production rules for IPM recommendations. |
| **Syllabus Alignment** | Mostly classification exercises | **Units 1, 2, 4, 5, 6 Fully Implemented** | Added Knowledge Representation, A\* search demo, multi-model evaluation, and PCA/clustering. |
| **Sample Testing** | Required manual path editing | **1-Click Built-in Verification Dropdown** | Instant demonstration of Apple Scab, Corn Rust, Tomato Blight, and Non-leaf objects. |

---

## 📋 8. Technical Specifications & Final Checklist

- [x] Original notebook preserved untouched (`AgriGenius_AI_ML_Practical_2026_ORIGINAL_BACKUP.ipynb`).
- [x] 54,305 PlantVillage images and 38 classes verified against canonical class counts.
- [x] All metrics measured on real data: TFLite 89.69% / RF 80.67% test accuracy — nothing hardcoded.
- [x] Dual-stage pipeline: MobileNetV2 leaf validation + 29-feature Random Forest.
- [x] 7 Machine Learning algorithms benchmarked and exported to CSV.
- [x] 15 publication-grade visualization graphs saved in `outputs/visualizations/`.
- [x] Unsupervised Learning: PCA scree plot, 2D projection, K-Means elbow, Hierarchical, DBSCAN.
- [x] Agricultural Expert System with forward-chaining rules and JSON knowledge base.
- [x] Unit 2 A\* heuristic pathfinding simulation with interactive obstacles.
- [x] Persistent SQLite prediction history with CSV download.
- [x] Zero compilation or import errors across all modules.
