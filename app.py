"""
AgriGenius — Explainable AI-Based Plant Disease Detection & Agricultural Decision Support System
================================================================================================
Main Application Entry Point (Streamlit)
Author: Senior AI/ML Engineer & Agricultural Data Scientist
Academic Year: Practical Examination 2026
"""

# Early DLL initialization to prevent Windows C-runtime conflict
try:
    from tensorflow.lite.python.interpreter import Interpreter
except Exception:
    pass

import os
import sys

# Ensure root path is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import streamlit as st

from pages.dashboard import render_dashboard
from pages.disease_detection import render_disease_detection
from pages.model_comparison import render_model_comparison
from pages.dataset_analysis import render_dataset_analysis
from pages.model_evaluation import render_model_evaluation
from pages.unsupervised_learning import render_unsupervised_learning
from pages.expert_system import render_expert_system
from pages.prediction_history import render_prediction_history
from pages.ai_search_demo import render_ai_search_demo


# Page Configuration
st.set_page_config(
    page_title="AgriGenius — Smart Plant Disease Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# High-Contrast Modern Agricultural Theme (Universal Light/Dark Support)
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Main Container Clean Background */
    .stApp {
        background-color: #f7faf7;
    }

    /* Headings */
    h1, h2, h3, h4 {
        color: #14532d;
        font-weight: 700;
        letter-spacing: -0.02em;
    }

    /* Banner text overrides */
    .banner-title {
        color: #ffffff !important;
    }
    .banner-sub {
        color: #dcfce7 !important;
    }

    /* Hide Default Streamlit Auto-Generated Sidebar File List */
    [data-testid="stSidebarNav"] {
        display: none !important;
    }

    /* Sidebar Background & Border */
    section[data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 1px solid #e2e8f0;
        box-shadow: 2px 0 8px rgba(0, 0, 0, 0.02);
    }

    /* Sidebar Radio Navigation Items */
    div[data-testid="stSidebarUserContent"] .stRadio label {
        font-size: 14px;
        font-weight: 600;
        color: #1e293b !important;
        padding: 6px 10px;
        border-radius: 6px;
        transition: all 0.2s;
    }

    div[data-testid="stSidebarUserContent"] .stRadio label:hover {
        background-color: #f0fdf4;
        color: #15803d !important;
    }

    /* Metrics Styling - High Contrast Cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        border-top: 3px solid #2e7d32;
    }

    div[data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-size: 13px !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    div[data-testid="stMetricValue"] {
        color: #166534 !important;
        font-size: 26px !important;
        font-weight: 800;
    }

    div[data-testid="stMetricDelta"] {
        color: #2e7d32 !important;
        font-size: 12px !important;
        font-weight: 600;
    }

    /* Primary Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #2e7d32 0%, #15803d 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 22px !important;
        font-weight: 700 !important;
        font-size: 14px !important;
        box-shadow: 0 4px 10px rgba(46, 125, 50, 0.25);
        transition: transform 0.15s, box-shadow 0.15s;
    }

    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 14px rgba(46, 125, 50, 0.35);
        color: #ffffff !important;
    }

    /* Universal Content Card Class */
    .agri-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        margin-bottom: 20px;
    }

    /* File Uploader Container */
    div[data-testid="stFileUploader"] {
        background: #ffffff;
        border: 2px dashed #bbf7d0;
        border-radius: 12px;
        padding: 16px;
    }

    /* Tab and Expander Styling */
    div[data-testid="stExpander"] {
        background: #ffffff;
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.03);
    }
</style>
""", unsafe_allow_html=True)


def main():
    # Sidebar Header & Branding
    st.sidebar.markdown("""
        <div style="text-align: center; padding: 12px 0 18px 0; border-bottom: 1px solid #e2e8f0; margin-bottom: 16px;">
            <div style="display: inline-block; background: #e8f5e9; border: 1px solid #81c784; border-radius: 50%; width: 56px; height: 56px; line-height: 54px; font-size: 28px;">
                🌾
            </div>
            <h2 style="color: #14532d; margin: 8px 0 2px 0; font-size: 22px; font-weight: 800;">AgriGenius</h2>
            <p style="color: #2e7d32; font-size: 12px; margin: 0; font-weight: 600; letter-spacing: 0.02em;">
                Plant Disease Intelligence System
            </p>
            <div style="margin-top: 8px;">
                <span style="background-color: #dcfce7; color: #166534; font-size: 11px; padding: 3px 10px; border-radius: 12px; font-weight: 700;">
                    Practical Examination 2026
                </span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Navigation Menu
    nav_options = [
        "🌾 Home Dashboard",
        "🔬 Plant Disease Detection",
        "📊 Model Comparison & Benchmark",
        "🌿 Dataset Exploration & Analytics",
        "📈 Model Evaluation & Examination Graphs",
        "🧩 PCA & Unsupervised Learning (Unit 6)",
        "🚜 Agricultural Expert System (Unit 1)",
        "📜 Prediction History Audit Log",
        "🧭 AI Search Demo (A* Navigation - Unit 2)"
    ]

    selected_page = st.sidebar.radio(
        "NAVIGATION:",
        nav_options,
        index=0
    )

    st.sidebar.markdown("<br>", unsafe_allow_html=True)

    # Technical Specifications Badge in Sidebar
    st.sidebar.markdown("""
        <div style="background: #f8fafc; padding: 14px; border-radius: 10px; border: 1px solid #e2e8f0; font-size: 12px;">
            <div style="font-weight: 800; color: #14532d; margin-bottom: 8px; font-size: 13px;">
                ⚙️ Technical Specifications
            </div>
            <div style="color: #334155; line-height: 1.6;">
                <div><b>Dataset:</b> PlantVillage (54,305 imgs)</div>
                <div><b>Classes:</b> 38 Categories</div>
                <div><b>Crops:</b> 14 Botanical Groups</div>
                <div><b>Features:</b> 29 (24 Color + 5 GLCM)</div>
                <div><b>Deep Model:</b> MobileNetV2 TFLite (measured)</div>
                <div><b>ML Baseline:</b> Real-data RF/DT/SVM (measured)</div>
                <div><b>Syllabus:</b> Units 1, 2, 4, 5, 6</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("""
        <div style="text-align: center; color: #94a3b8; font-size: 11px; margin-top: 20px;">
            AgriGenius v2.0 • Practical Exam 2026
        </div>
    """, unsafe_allow_html=True)

    # Route to Selected Page
    if selected_page == "🌾 Home Dashboard":
        render_dashboard()
    elif selected_page == "🔬 Plant Disease Detection":
        render_disease_detection()
    elif selected_page == "📊 Model Comparison & Benchmark":
        render_model_comparison()
    elif selected_page == "🌿 Dataset Exploration & Analytics":
        render_dataset_analysis()
    elif selected_page == "📈 Model Evaluation & Examination Graphs":
        render_model_evaluation()
    elif selected_page == "🧩 PCA & Unsupervised Learning (Unit 6)":
        render_unsupervised_learning()
    elif selected_page == "🚜 Agricultural Expert System (Unit 1)":
        render_expert_system()
    elif selected_page == "📜 Prediction History Audit Log":
        render_prediction_history()
    elif selected_page == "🧭 AI Search Demo (A* Navigation - Unit 2)":
        render_ai_search_demo()


if __name__ == "__main__":
    main()
