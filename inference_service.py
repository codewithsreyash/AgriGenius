"""
AgriGenius — Dedicated Deep Learning Inference Service
======================================================
Runs as an isolated background daemon to guarantee 100% conflict-free
execution of TensorFlow Lite MobileNetV2 on Windows.
Bypasses Streamlit's in-process C-runtime DLL locks completely.
Listens on http://127.0.0.1:5050
"""

import sys
import os
import json
import base64
import io
import numpy as np
from PIL import Image
from http.server import HTTPServer, BaseHTTPRequestHandler

# Set paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "plant_disease_model.tflite")
CLASSES_PATH = os.path.join(BASE_DIR, "data", "class_names.json")

print("[Inference Service] Loading TFLite model...")
from tensorflow.lite.python.interpreter import Interpreter

interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
in_idx = input_details[0]["index"]
out_idx = output_details[0]["index"]

with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

print(f"[Inference Service] Model ready! Classes: {len(class_names)}")


class InferenceHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress noisy standard logging
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy", "classes": len(class_names)}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/predict":
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len)
                data = json.loads(body.decode("utf-8"))

                # Accept image as base64 or file path
                if "image_path" in data and os.path.exists(data["image_path"]):
                    pil_img = Image.open(data["image_path"]).convert("RGB")
                elif "image_b64" in data:
                    img_bytes = base64.b64decode(data["image_b64"])
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                else:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "No valid image provided"}).encode("utf-8"))
                    return

                # Preprocess for MobileNetV2 TFLite (224x224, pixel / 255.0 -> [0,1]).
                # Verified empirically: this model was trained with rescale=1/255;
                # [-1,1] normalization collapses all predictions to one class.
                img_resized = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
                arr = np.array(img_resized, dtype=np.float32)
                norm_input = arr / 255.0
                batch_input = np.expand_dims(norm_input, axis=0)

                # Execute inference
                interpreter.set_tensor(in_idx, batch_input)
                interpreter.invoke()
                probs = interpreter.get_tensor(out_idx)[0].tolist()

                response = {
                    "success": True,
                    "engine": "MobileNetV2 Deep Learning (TFLite Daemon)",
                    "probabilities": probs,
                    "top_index": int(np.argmax(probs)),
                    "top_class": class_names[int(np.argmax(probs))],
                    "top_confidence": float(np.max(probs))
                }

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(response).encode("utf-8"))

            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()


def run_server(port=5050):
    server = HTTPServer(("127.0.0.1", port), InferenceHandler)
    print(f"[Inference Service] Listening on http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5050
    run_server(port)
