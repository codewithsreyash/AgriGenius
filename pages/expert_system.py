"""
AgriGenius - Agricultural Expert System (Page 7 - Unit 1 Syllabus)
==================================================================
Rule-based decision support system implementing:
1. Structured Agricultural Knowledge Base (`data/disease_information.json` & `data/treatment_database.json`)
2. Forward-Chaining Inference Engine (`modules/expert_rules.py`)
3. Cultural Prevention, Integrated Pest Management (IPM), and Expert Escalation Triggers
"""

import streamlit as st
import json
import os
import pandas as pd

from modules.expert_rules import AgriculturalExpertSystem
from modules.preprocessing import CLASS_NAMES_38, format_class_name


def render_expert_system():
    st.markdown("""
        <div style="background: linear-gradient(135deg, #14532d 0%, #166534 60%, #15803d 100%); padding: 22px 26px; border-radius: 12px; color: white; margin-bottom: 22px; box-shadow: 0 4px 12px rgba(20, 83, 45, 0.15);">
            <h2 class="banner-title" style="color: #ffffff !important; margin: 0; font-size: 24px; font-weight: 800;">🌾 Agricultural Expert System & Decision Support</h2>
            <p class="banner-sub" style="color: #dcfce7 !important; margin: 4px 0 0 0; font-size: 13.5px; font-weight: 500;">
                Unit 1 Curriculum Alignment: Knowledge Representation, Production Rules & Forward-Chaining Inference
            </p>
        </div>
    """, unsafe_allow_html=True)

    expert_system = AgriculturalExpertSystem()

    st.markdown("""
    ### 🧠 How the Expert System Works (AIML Unit 1 Theory)
    An **Expert System** emulates the decision-making ability of a human specialist (e.g. Senior Agronomist).
    It separates **Domain Knowledge** from the **Inference Mechanism**:
    1. **Knowledge Base (KB):** Declarative facts representing phytopathology profiles, pathogen behaviors, 
       and IPM interventions stored in structured JSON schema.
    2. **Working Memory:** Dynamic state facts gathered from the user or the AI classifier 
       (`Crop`, `Predicted Disease`, `Confidence`, `Leaf Integrity`).
    3. **Inference Engine (Forward Chaining):** Evaluates condition predicates $IF(Condition) \\rightarrow THEN(Action)$ 
       to deduce emergency levels, irrigation protocols, cultural sanitations, and extension officer escalation.
    """)

    st.markdown("---")
    st.subheader("🔍 Interactive Disease Knowledge Base & Diagnostic Rules Explorer")

    # Crop & Disease Selector
    crops = sorted(list(set([format_class_name(c)[0] for c in CLASS_NAMES_38])))
    col_sel1, col_sel2 = st.columns(2)

    with col_sel1:
        selected_crop = st.selectbox("1. Filter by Agricultural Crop:", ["All Crops"] + crops)

    filtered_classes = CLASS_NAMES_38
    if selected_crop != "All Crops":
        filtered_classes = [c for c in CLASS_NAMES_38 if format_class_name(c)[0] == selected_crop]

    display_options = {c: f"{format_class_name(c)[0]} — {format_class_name(c)[1]}" for c in filtered_classes}

    with col_sel2:
        selected_class = st.selectbox(
            "2. Select Plant Disease Category:",
            options=filtered_classes,
            format_func=lambda x: display_options[x]
        )

    # Simulated Confidence Slider to demonstrate Rule Firing
    st.markdown("#### Dynamic Working Memory Parameter (Simulated Confidence)")
    sim_confidence = st.slider("Model Prediction Confidence (%):", min_value=10, max_value=100, value=85, step=5)

    # Fire Inference Engine
    crop_name, disease_name = format_class_name(selected_class)
    disease_info = expert_system.knowledge_base.get(selected_class, {})
    treatment_info = expert_system.treatment_base.get(selected_class, {})

    facts = {
        "class_name": selected_class,
        "crop": crop_name,
        "disease": disease_name,
        "is_healthy": "healthy" in selected_class.lower(),
        "confidence": sim_confidence / 100.0,
        "pathogen": disease_info.get("pathogen", "Unknown")
    }

    inference_output = expert_system.forward_chain(facts)
    fired_rules = inference_output["fired_rules"]
    advisory = inference_output["inferred_advisory"]

    st.markdown("---")

    # Display Inference Engine Fired Rules
    st.subheader("⚡ Inference Engine Execution Summary")
    st.markdown(f"**Triggered Rules:** `{', '.join(fired_rules)}`")

    card_color = "#e8f5e9" if facts["is_healthy"] else "#fff3e0"
    st.markdown(f"""
    <div style="background-color: {card_color}; padding: 16px; border-radius: 8px; border-left: 5px solid #2e7d32; margin-bottom: 20px;">
        <h3 style="margin: 0; color: #1b5e20;">Action Priority: {advisory.get('action_priority', 'Standard Monitoring')}</h3>
        <p style="margin: 6px 0 0 0; font-size: 15px; color: #333;">{advisory.get('advisory', 'Inspect crop regularly.')}</p>
    </div>
    """, unsafe_allow_html=True)

    # Comprehensive Disease Dossier
    col_d1, col_d2 = st.columns(2)

    with col_d1:
        st.markdown("### 🧬 Pathology & Biological Profile")
        st.write(f"**Crop Common Name:** {crop_name}")
        st.write(f"**Botanical / Scientific Name:** *{disease_info.get('scientific_name', 'N/A')}*")
        st.write(f"**Pathogen Type:** {disease_info.get('pathogen', 'N/A')}")
        st.write(f"**Symptom Severity:** {disease_info.get('severity', 'Moderate')}")
        st.write(f"**Visible Symptoms:** {disease_info.get('symptoms', 'N/A')}")
        st.write(f"**Optimal Environmental Conditions:** {disease_info.get('favorable_conditions', 'N/A')}")

    with col_d2:
        st.markdown("### 🚜 Agronomic Management Protocol")
        st.write(f"**Irrigation Directive:** {advisory.get('irrigation_protocol', 'Maintain root-zone irrigation; avoid wetting foliage.')}")
        
        st.markdown("#### Cultural Prevention Practices")
        cults = treatment_info.get("cultural_practices", ["Maintain proper plant spacing.", "Remove weed hosts."])
        for cp in cults:
            st.write(f"• {cp}")

        st.markdown("#### Biological & Organic Interventions")
        orgs = treatment_info.get("organic_treatments", ["Neem extract sprays.", "Beneficial Trichoderma soil inoculants."])
        if isinstance(orgs, list):
            for op in orgs:
                st.write(f"• {op}")
        else:
            st.write(f"• {orgs}")

    st.markdown("---")
    st.error(f"""
    ### 🚨 Expert Escalation Trigger (Extension Officer Consultation)
    **Threshold:** {treatment_info.get('expert_threshold', 'Consult local KVK if canopy defoliation exceeds 20%.')}
    
    *Disclaimer: AgriGenius provides educational decision support. Chemical applications must comply with local government 
    agricultural directives and state pesticide safety regulations.*
    """)


if __name__ == "__main__":
    render_expert_system()
