"""
AgriGenius - Prediction History Audit Log (Page 8)
==================================================
Persistent SQLite storage of past diagnoses, leaf validation checks,
confidence scores, timestamps, and alert flags.
"""

import streamlit as st
import pandas as pd
import os

from modules.database import get_prediction_history, clear_prediction_history


def render_prediction_history():
    st.markdown("""
        <div style="background: linear-gradient(135deg, #14532d 0%, #166534 60%, #15803d 100%); padding: 22px 26px; border-radius: 12px; color: white; margin-bottom: 22px; box-shadow: 0 4px 12px rgba(20, 83, 45, 0.15);">
            <h2 class="banner-title" style="color: #ffffff !important; margin: 0; font-size: 24px; font-weight: 800;">📜 Prediction History & Audit Log</h2>
            <p class="banner-sub" style="color: #dcfce7 !important; margin: 4px 0 0 0; font-size: 13.5px; font-weight: 500;">
                Persistent SQLite Registry Tracking Field Diagnoses, Leaf Validation, and Advisory Flags
            </p>
        </div>
    """, unsafe_allow_html=True)

    records = get_prediction_history(limit=100)

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        if st.button("🗑️ Clear History Log", type="secondary"):
            clear_prediction_history()
            st.success("Prediction history cleared successfully!")
            st.rerun()

    if not records:
        st.info("No prediction history recorded yet. Upload a leaf image on the Disease Detection page to generate records.")
        return

    df = pd.DataFrame(records)

    # Format dataframe for presentation
    df["Confidence"] = df["confidence"].apply(lambda c: f"{c*100:.1f}%" if c <= 1.0 else f"{c:.1f}%")
    df["Leaf Verified"] = df["is_leaf"].apply(lambda v: "✅ Verified Leaf" if v == 1 else "❌ Non-Leaf")

    display_df = df[["timestamp", "image_name", "crop", "disease", "Confidence", "Leaf Verified", "status", "warning_flag"]]
    display_df.columns = ["Timestamp", "Image Name", "Crop", "Diagnosis", "Confidence", "Foliage Status", "Outcome", "Alert Flags"]

    st.subheader(f"Total Diagnoses Logged: {len(display_df)}")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # CSV Export Button
    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Export History to CSV",
        data=csv_bytes,
        file_name="agrigenius_prediction_history.csv",
        mime="text/csv"
    )


if __name__ == "__main__":
    render_prediction_history()
