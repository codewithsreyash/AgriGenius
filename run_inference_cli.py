"""
AgriGenius — CLI Direct Subprocess Inference Worker
Fallback if HTTP port is unavailable.
"""

import sys
import json
import numpy as np
from PIL import Image

image_path = sys.argv[1]
from tensorflow.lite.python.interpreter import Interpreter

interpreter = Interpreter(model_path="models/plant_disease_model.tflite")
interpreter.allocate_tensors()
in_det = interpreter.get_input_details()
out_det = interpreter.get_output_details()

pil_img = Image.open(image_path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
arr = np.array(pil_img, dtype=np.float32)
norm = arr / 255.0  # verified: model expects [0,1] scaling
batch = np.expand_dims(norm, axis=0)

interpreter.set_tensor(in_det[0]["index"], batch)
interpreter.invoke()
probs = interpreter.get_tensor(out_det[0]["index"])[0].tolist()

print(json.dumps({"success": True, "probabilities": probs}))
