"""
AgriGenius - Plant Disease Detection & Diagnostic Center (Page 2)
=================================================================
Core live diagnosis workflow:
1. File upload (JPG, JPEG, PNG) or 1-click test sample selection.
2. Dual-stage validation: MobileNetV2 / Botanical Foliage leaf vs non-leaf filter.
3. 29-feature color & GLCM texture extraction (Explainable AI).
4. Calibrated Outlier distance check (unfamiliar image guard).
5. Deep Learning 38-Class MobileNetV2 inference with Top-3 probability distribution.
6. Agricultural Expert System action plan (Unit 1 Decision Support).
"""

# Early DLL initialization to prevent Windows C-runtime conflict
try:
    from tensorflow.lite.python.interpreter import Interpreter
except Exception:
    pass

import streamlit as st
import os
import cv2
import numpy as np
from PIL import Image
import pandas as pd

from modules.prediction import AgriGeniusPredictor
from modules.feature_extraction import FEATURE_NAMES
from modules.preprocessing import format_class_name


@st.cache_resource
def get_cached_predictor():
    """Caches the predictor in memory for instant <50ms inference."""
    return AgriGeniusPredictor()


def render_disease_detection():
    # Header Banner - Clean Professional Green
    st.markdown("""
        <div style="background: linear-gradient(135deg, #14532d 0%, #166534 60%, #15803d 100%); padding: 22px 26px; border-radius: 12px; color: white; margin-bottom: 22px; box-shadow: 0 4px 12px rgba(20, 83, 45, 0.15);">
            <div style="display: flex; align-items: center; gap: 14px;">
                <span style="font-size: 32px;">🔬</span>
                <div>
                    <h2 class="banner-title" style="color: #ffffff !important; margin: 0; font-size: 24px; font-weight: 800; letter-spacing: -0.01em;">
                        Plant Disease Detection & Diagnostic Center
                    </h2>
                    <p class="banner-sub" style="color: #dcfce7 !important; margin: 4px 0 0 0; font-size: 13.5px; font-weight: 500;">
                        Dual-Stage Pipeline: Botanical Leaf Validation → 29-Feature Extraction → Deep Phytopathological Classification
                    </p>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    predictor = get_cached_predictor()

    # Input Selection Container
    with st.container():
        st.markdown("### 📤 Step 1: Provide Plant Leaf Photograph")
        col_input1, col_input2 = st.columns([1.2, 0.8])

        selected_sample = None
        uploaded_file = None

        with col_input1:
            uploaded_file = st.file_uploader(
                "Upload custom leaf image (JPG, JPEG, PNG):",
                type=["jpg", "jpeg", "png"],
                help="High-contrast leaf images under clear lighting yield the most accurate diagnosis."
            )

        with col_input2:
            sample_dir = "data/test_samples"
            available_samples = []
            if os.path.exists(sample_dir):
                available_samples = [f for f in sorted(os.listdir(sample_dir)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

            sample_choice = st.selectbox(
                "Or choose from verified examination test samples:",
                ["-- Select a sample --"] + available_samples,
                index=0
            )
            if sample_choice != "-- Select a sample --":
                selected_sample = os.path.join(sample_dir, sample_choice)

        # 1-Click Quick Select Buttons
        st.markdown("<div style='font-size: 13px; font-weight: 600; color: #166534; margin: 10px 0 6px 0;'>⚡ Quick 1-Click Test Samples for Viva Demonstration:</div>", unsafe_allow_html=True)
        qcols = st.columns(6)
        quick_samples = [
            ("sample_apple_scab.jpg", "🍎 Apple Scab"),
            ("sample_corn_common_rust.jpg", "🌽 Corn Rust"),
            ("sample_pepper_bacterial_spot.jpg", "🫑 Pepper Spot"),
            ("sample_tomato_healthy.jpg", "🍅 Tomato Healthy"),
            ("sample_tomato_late_blight.jpg", "🍂 Tomato Blight"),
            ("sample_non_leaf_object.jpg", "🚫 Non-Leaf Object")
        ]
        for c, (q_file, q_label) in zip(qcols, quick_samples):
            if c.button(q_label, use_container_width=True):
                q_path = os.path.join(sample_dir, q_file)
                if os.path.exists(q_path):
                    selected_sample = q_path
                    st.session_state["active_sample_path"] = q_path

    # Check session state for quick buttons
    if selected_sample is None and "active_sample_path" in st.session_state:
        if os.path.exists(st.session_state["active_sample_path"]):
            selected_sample = st.session_state["active_sample_path"]

    # Resolve active image
    active_img_pil = None
    image_display_name = "leaf_image.jpg"

    if uploaded_file is not None:
        try:
            active_img_pil = Image.open(uploaded_file).convert("RGB")
            image_display_name = uploaded_file.name
        except Exception as e:
            st.error(f"Error reading uploaded image: {e}")
    elif selected_sample is not None and os.path.exists(selected_sample):
        try:
            active_img_pil = Image.open(selected_sample).convert("RGB")
            image_display_name = os.path.basename(selected_sample)
        except Exception as e:
            st.error(f"Error loading sample: {e}")

    if active_img_pil is None:
        st.info("👆 Upload an image above or click one of the quick test sample buttons to run live diagnosis.")
        return

    # Image Preview & Analysis Layout
    st.markdown("---")
    preview_col, result_col = st.columns([1, 1.3])

    with preview_col:
        with st.container():
            st.markdown("#### 📷 Image Under Diagnosis")
            st.image(active_img_pil, caption=f"File: {image_display_name}", use_column_width=True)

            w, h = active_img_pil.size
            st.caption(f"**Resolution:** `{w} × {h} px` | **Color Space:** `RGB`")

            arr_img = np.array(active_img_pil)
            r_mean, g_mean, b_mean = np.mean(arr_img[:, :, 0]), np.mean(arr_img[:, :, 1]), np.mean(arr_img[:, :, 2])
            st.caption(f"**Channel Means:** Red: `{r_mean:.1f}` | Green: `{g_mean:.1f}` | Blue: `{b_mean:.1f}`")

    with result_col:
        with st.spinner("Executing dual-stage classification pipeline..."):
            result = predictor.predict(arr_img, image_name=image_display_name)

        # STAGE 1: Leaf Validation Check
        if not result["is_leaf"]:
            st.markdown(f"""
                <div style="background: #ffffff; border: 2px solid #ef4444; border-radius: 12px; padding: 20px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(239, 68, 68, 0.08);">
                    <div style="color: #dc2626; font-size: 12px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em;">
                        ❌ STAGE 1 SAFETY GUARD TRIGGERED
                    </div>
                    <h3 style="color: #991b1b !important; margin: 8px 0 10px 0; font-size: 22px;">
                        Non-Leaf Image Detected
                    </h3>
                    <p style="color: #475569; margin: 0; font-size: 14px; line-height: 1.6;">
                        <b>Safety Assessment:</b> {result.get('message', 'Foliage spectral pattern absent.')}<br>
                        <b>Leaf Confidence:</b> {result.get('leaf_probability', 0.0)*100:.1f}% (Trained MobileNetV2 validator, threshold: 50%).
                    </p>
                    <div style="margin-top: 14px; padding: 12px; background: #fef2f2; border-radius: 8px; border: 1px solid #fecaca; font-size: 13px; color: #991b1b; line-height: 1.5;">
                        🛡️ <b>Examiner Note:</b> AgriGenius strictly rejects non-agricultural objects (metal, furniture, documents, noise) to prevent black-box hallucinated diagnoses.
                    </div>
                </div>
            """, unsafe_allow_html=True)
            return

        # STAGE 2: Valid Leaf -> Display Diagnosis
        crop_name = result["crop"]
        disease_name = result["disease"]
        confidence = result["confidence"]
        is_healthy = "healthy" in result["class_name"].lower()

        # Modern Crisp Green & White Diagnosis Card
        badge_text = "HEALTHY VIGOR" if is_healthy else "PATHOLOGY DETECTED"
        badge_bg = "#dcfce7" if is_healthy else "#fee2e2"
        badge_fg = "#166534" if is_healthy else "#991b1b"
        border_top = "#16a34a" if is_healthy else "#ea580c"

        st.markdown(f"""
            <div style="background: #ffffff; border: 1px solid #e2e8f0; border-top: 5px solid {border_top}; border-radius: 12px; padding: 22px; margin-bottom: 18px; box-shadow: 0 4px 12px rgba(0,0,0,0.04);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="background: {badge_bg}; color: {badge_fg}; font-size: 11px; font-weight: 800; padding: 4px 10px; border-radius: 12px; text-transform: uppercase; letter-spacing: 0.04em;">
                        {badge_text}
                    </span>
                    <span style="font-size: 12px; font-weight: 600; color: #166534; background: #f0fdf4; padding: 3px 10px; border-radius: 12px; border: 1px solid #bbf7d0;">
                        🌿 Leaf Verified: {result.get('leaf_probability', 1.0)*100:.1f}%
                    </span>
                </div>
                <div style="color: #64748b; font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em;">
                    Target Crop: {crop_name}
                </div>
                <h1 style="color: #14532d !important; margin: 4px 0 10px 0; font-size: 26px; font-weight: 800;">
                    {crop_name} — {disease_name}
                </h1>
                <div style="display: flex; align-items: baseline; gap: 10px; padding-top: 8px; border-top: 1px solid #f1f5f9;">
                    <span style="font-size: 13.5px; font-weight: 600; color: #475569;">Diagnostic Confidence:</span>
                    <span style="font-size: 26px; font-weight: 900; color: #15803d;">{confidence:.1f}%</span>
                    <span style="font-size: 12px; color: #64748b;">({result.get('engine_name', 'MobileNetV2 Deep Learning')})</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        if result.get("engine_name") != "MobileNetV2 TFLite (plant_disease_model.tflite)":
            st.error(f"⚠️ **Engine Alert:** Expected the verified TFLite disease model but got '{result.get('engine_name')}'. Prediction reliability is not guaranteed.")

        if result.get("is_uncertain"):
            st.warning("⚠️ **Low Confidence:** The model cannot confidently classify this image. Treat the prediction as a suggestion and verify manually.")

        # Top 3 Candidates
        with st.container():
            st.markdown("##### 📊 Top 3 Candidate Class Predictions")
            top_cands = result["top_candidates"]
            for cand in top_cands:
                prob = cand["probability"]
                st.write(f"**{cand['crop']} — {cand['disease']}** (`{prob:.1f}%`)")
                st.progress(min(1.0, prob / 100.0))

            dist = result["feature_distance"]
            thresh = result["distance_threshold"]
            st.caption(f"📍 **Feature Distance:** Nearest training neighbor distance = `{dist:.2f}` (Threshold: `{thresh:.2f}`)")

    # SECTION 3: Agricultural Expert System (Unit 1 Syllabus)
    st.markdown("---")
    st.markdown("### 🌾 Agricultural Expert System Advisory (Unit 1 Decision Support)")

    rec = result.get("expert_recommendation", {})
    fired_rules = rec.get("fired_rules", [])
    disease_prof = rec.get("disease_profile", {})
    treatment_prof = rec.get("treatment_profile", {})
    inferred_adv = rec.get("inferred_advisory", {})

    st.markdown(f"**Inference Engine Status:** Forward-chaining matched working memory against rules: `{', '.join(fired_rules)}`")

    exp_col1, exp_col2, exp_col3 = st.columns(3)
    with exp_col1:
        with st.container():
            st.markdown("<h4 style='color: #14532d; margin: 0 0 10px 0; font-size: 16px;'>🧬 Pathogen Profile</h4>", unsafe_allow_html=True)
            st.write(f"**Pathogen:** {disease_prof.get('pathogen', 'N/A')}")
            st.write(f"**Severity:** {disease_prof.get('severity', 'Moderate')}")
            st.write(f"**Symptoms:** {disease_prof.get('symptoms', 'N/A')}")
            st.write(f"**Favorable Weather:** {disease_prof.get('favorable_conditions', 'N/A')}")

    with exp_col2:
        with st.container():
            st.markdown("<h4 style='color: #14532d; margin: 0 0 10px 0; font-size: 16px;'>🌿 Cultural Practices</h4>", unsafe_allow_html=True)
            cult_practices = treatment_prof.get("cultural_practices", [
                "Prune infected foliage immediately.",
                "Avoid overhead irrigation; use drip watering.",
                "Ensure wide spacing for air circulation."
            ])
            for p in cult_practices:
                st.write(f"• {p}")

    with exp_col3:
        with st.container():
            st.markdown("<h4 style='color: #991b1b; margin: 0 0 10px 0; font-size: 16px;'>🛡️ Escalation & IPM</h4>", unsafe_allow_html=True)
            st.write(f"**Action Priority:** {inferred_adv.get('action_priority', 'Standard Monitoring')}")
            org_tr = treatment_prof.get("organic_treatments", ["Bio-fungicides like Trichoderma or Bacillus"])
            st.write(f"**Organic/Biological:** {org_tr[0] if isinstance(org_tr, list) else org_tr}")
            st.error(f"🚨 **Expert Threshold:** {treatment_prof.get('expert_threshold', 'Consult local KVK if spread exceeds 20%.')}")

    # SECTION 4: Explainable AI - Extracted 29 Features Table
    with st.expander("🔍 Explainable AI: View Extracted 29 Color & Texture Features"):
        st.write("""
        AgriGenius extracts **29 handcrafted mathematical features** directly from this image.
        Below are the exact values computed across RGB histograms and GLCM texture properties:
        """)
        feats = result["extracted_features"]
        feat_df = pd.DataFrame({
            "Feature Name": FEATURE_NAMES,
            "Extracted Value": feats,
            "Category": ["Red Channel Histogram"] * 8 + ["Green Channel Histogram"] * 8 + ["Blue Channel Histogram"] * 8 + ["GLCM Texture Metric"] * 5
        })
        st.dataframe(feat_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render_disease_detection()
