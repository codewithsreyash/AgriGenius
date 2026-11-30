"""
AgriGenius - Model Performance and Comparison (Page 3)
======================================================
Comprehensive benchmarking of 7 Machine Learning algorithms:
1. Decision Tree Classifier
2. Random Forest Classifier
3. Logistic Regression
4. K-Nearest Neighbours (KNN)
5. Support Vector Machine (SVM with RBF Kernel)
6. Gaussian Naive Bayes
7. AdaBoost Classifier
"""

import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns


def render_model_comparison():
    st.markdown("""
        <div style="background: linear-gradient(135deg, #14532d 0%, #166534 60%, #15803d 100%); padding: 22px 26px; border-radius: 12px; color: white; margin-bottom: 22px; box-shadow: 0 4px 12px rgba(20, 83, 45, 0.15);">
            <h2 class="banner-title" style="color: #ffffff !important; margin: 0; font-size: 24px; font-weight: 800;">📊 Model Performance & Multi-Algorithm Benchmark</h2>
            <p class="banner-sub" style="color: #dcfce7 !important; margin: 4px 0 0 0; font-size: 13.5px; font-weight: 500;">
                Empirical Evaluation Across 7 Machine Learning Classifiers Using 29 Handcrafted Color & Texture Features
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### 🔬 Methodology & Experimental Integrity
    - **Dataset Split:** Stratified 70% Training, 15% Validation, 15% Testing with `SEED = 42`.
    - **Zero Data Leakage:** Preprocessing transformations (`StandardScaler`, distance scalers) are fitted 
      **strictly on the training partition** and applied without re-fitting onto validation/test splits.
    - **Feature Space:** Consistent 29 handcrafted features (24 RGB normalized histogram bins + 5 GLCM texture metrics).
    """)

    # 1. Primary Benchmark Table
    csv_path = "outputs/results/model_comparison.csv"
    if os.path.exists(csv_path):
        df_comp = pd.read_csv(csv_path)
        # Normalize column names for display regardless of schema version
        rename = {c: c.replace("Val ", "") for c in df_comp.columns}
        df_comp = df_comp.rename(columns=rename)
    else:
        st.warning("No benchmark results found. Run `python train_and_evaluate.py` "
                   "on the real PlantVillage dataset to generate measured metrics.")
        return

    st.subheader("📋 Comprehensive Model Comparison Table (Validation Split)")
    acc_col = "Accuracy" if "Accuracy" in df_comp.columns else df_comp.columns[1]
    f1_col = "Macro F1" if "Macro F1" in df_comp.columns else [c for c in df_comp.columns if "F1" in c][0]
    st.dataframe(df_comp.style.highlight_max(subset=[acc_col, f1_col], color="#c8e6c9"), use_container_width=True, hide_index=True)

    # 2. Visualizations Layout
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("📈 Accuracy vs Macro F1-Score")
        chart_path = "outputs/visualizations/model_benchmark_comparison.png"
        if os.path.exists(chart_path):
            st.image(chart_path, caption="Comparative Accuracy and Macro F1 Across Models", use_column_width=True)
        else:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(df_comp["Model"], df_comp["Accuracy"], color="#2e7d32")
            ax.set_ylabel("Accuracy (%)")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig)

    with col_chart2:
        st.subheader("⏱️ Computational Efficiency (Training Time)")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=df_comp.sort_values("Training Time (s)"), x="Training Time (s)", y="Model", palette="Greens_r", ax=ax)
        ax.set_xlabel("Training Time (Seconds)")
        ax.set_title("Training Duration by Model Architecture")
        plt.tight_layout()
        st.pyplot(fig)

    # 3. Stratified K-Fold Cross-Validation Section
    st.markdown("---")
    st.subheader("🔁 Stratified K-Fold Cross-Validation (Unit 4 & 5)")
    st.write("""
    To verify generalization stability and prevent split bias, **Stratified 3-Fold Cross-Validation** 
    was executed across the entire training dataset:
    """)

    cv_csv = "outputs/results/kfold_cv_results.csv"
    if os.path.exists(cv_csv):
        df_cv = pd.read_csv(cv_csv)
        st.dataframe(df_cv, use_container_width=False, hide_index=True)
        mean_row = df_cv[df_cv["Fold"].astype(str).str.contains("Mean", na=False)]
        if not mean_row.empty:
            st.caption(f"Measured CV summary: **{mean_row.iloc[0]['Accuracy (%)']}**")
    else:
        st.info("Cross-validation results not yet generated. Run `python train_and_evaluate.py`.")

    st.markdown("""
    > **Key Observation for Viva / Examiner:**
    > - Low standard deviation across stratified folds indicates stable generalization.
    > - Ensemble methods (Random Forest / AdaBoost) combine many weak learners to reduce variance.
    """)


if __name__ == "__main__":
    render_model_comparison()
