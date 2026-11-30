"""
AgriGenius - Gradio Demonstration Interface (Compatibility Edition)
===================================================================
Preserves the original notebook's interactive Gradio deployment (Section 7.8 & 8.11).
Uses the same optimized pipeline artifacts and dual-stage validation logic.

To run:
    python gradio_app.py
"""

import gradio as gr
import numpy as np
from PIL import Image
from modules.prediction import AgriGeniusPredictor

predictor = AgriGeniusPredictor()


def gradio_predict(input_image):
    if input_image is None:
        return "⚠️ Please upload or select a plant leaf image."

    res = predictor.predict(input_image, image_name="gradio_input.jpg")

    if not res["is_leaf"]:
        return (
            "❌ NON-LEAF IMAGE DETECTED\n"
            "--------------------------\n"
            f"Leaf Probability: {res.get('leaf_probability', 0.0)*100:.1f}%\n"
            f"Reason: {res.get('message', 'Foliage spectrum absent.')}\n\n"
            "Safety Protocol: AgriGenius rejects non-leaf imagery to prevent false disease predictions.\n"
            "Please upload a clear photograph of a crop leaf."
        )

    output_lines = [
        "🌾 AGRIGENIUS DIAGNOSTIC REPORT",
        "================================",
        f"Crop: {res['crop']}",
        f"Diagnosis: {res['disease']}",
        f"Confidence Score: {res['confidence']:.1f}%\n",
        f"Foliage Verification: Passed ({res['leaf_probability']*100:.1f}%)\n"
    ]

    # Warnings
    if res["warning_flags"]:
        output_lines.append("⚠️ WARNING ALERTS:")
        for w in res["warning_flags"]:
            output_lines.append(f"  • {w}")
        output_lines.append("")

    # Top 3 Candidates
    output_lines.append("📊 Top 3 Candidate Classifications:")
    for cand in res["top_candidates"]:
        output_lines.append(f"  - {cand['crop']} ({cand['disease']}): {cand['probability']:.1f}%")

    output_lines.append("\n📍 Out-of-Distribution Check:")
    output_lines.append(f"  Nearest Feature Distance: {res['feature_distance']:.2f} (Threshold: {res['distance_threshold']:.2f})")

    # Expert System Advisory
    rec = res.get("expert_recommendation", {})
    adv = rec.get("inferred_advisory", {})
    treat = rec.get("treatment_profile", {})

    output_lines.append("\n🚜 AGRICULTURAL EXPERT SYSTEM ADVISORY:")
    output_lines.append(f"  Action Priority: {adv.get('action_priority', 'Standard Monitoring')}")
    output_lines.append(f"  Advisory: {adv.get('advisory', 'Inspect regularly.')}")
    output_lines.append(f"  Escalation: {treat.get('expert_threshold', 'Consult local KVK if spread exceeds 20%.')}")

    return "\n".join(output_lines)


demo = gr.Interface(
    fn=gradio_predict,
    inputs=gr.Image(type="numpy", label="Upload Plant Leaf Image"),
    outputs=gr.Textbox(label="AgriGenius Diagnostic Report", lines=18),
    title="🌾 AgriGenius — Plant Disease Detection & Smart Farming Assistant",
    description=(
        "Dual-Stage Explainable AI System: Pretrained MobileNetV2 verifies leaf authenticity, "
        "followed by 29 handcrafted color/texture features analyzed via Random Forest with "
        "Nearest-Neighbor outlier detection and Rule-Based Expert Decision Support."
    ),
    examples=[
        ["data/test_samples/sample_apple_scab.jpg"],
        ["data/test_samples/sample_corn_common_rust.jpg"],
        ["data/test_samples/sample_pepper_bacterial_spot.jpg"],
        ["data/test_samples/sample_tomato_healthy.jpg"],
        ["data/test_samples/sample_non_leaf_object.jpg"]
    ] if gr.__version__ else None
)

if __name__ == "__main__":
    print("Launching AgriGenius Gradio Web Interface on local server...")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
