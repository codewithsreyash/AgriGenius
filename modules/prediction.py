"""
AgriGenius - Safe Plant Disease Prediction Engine
=================================================
Single-engine inference pipeline (no silent model switching):

Stage 1: Botanical leaf validation via the trained binary MobileNetV2
         Keras model (models/leaf_validation_model.keras).
Stage 2: 29 handcrafted feature extraction (24 RGB histogram + 5 GLCM texture)
         used for explainability and the nearest-neighbor unfamiliar guard.
Stage 3: ONE verified 38-class disease classifier:
         models/plant_disease_model.tflite (float32, input [1,224,224,3],
         output [1,38] softmax probabilities). Class order is verified
         against data/class_names.json and empirically on labeled images.
Stage 4: Outlier distance checking via the Random-Forest pipeline's
         NearestNeighbors guard (advisory flag only, never a classifier).
Stage 5: Agricultural Expert System (Unit 1 forward-chaining + SQLite history)

If the TFLite model cannot be loaded or verified, predict() returns an
explicit error - it never silently falls back to a different model.
"""

import os

# TensorFlow is imported lazily via _ensure_tf(): on Windows its DLL init is
# intermittently flaky, so a failed first attempt must be retryable instead of
# permanently disabling both the leaf validator and the TFLite interpreter.
_tf = None
_TFLiteInterpreter = None
_TF_IMPORT_ERROR = None


def _ensure_tf() -> bool:
    """Imports TensorFlow (and the TFLite interpreter) on demand.

    Returns True when both are available. Safe to call repeatedly - a failed
    attempt is retried on the next call.
    """
    global _tf, _TFLiteInterpreter, _TF_IMPORT_ERROR
    if _tf is not None and _TFLiteInterpreter is not None:
        return True
    try:
        import tensorflow as tf
        from tensorflow.lite.python.interpreter import Interpreter
        _tf = tf
        _TFLiteInterpreter = Interpreter
        _TF_IMPORT_ERROR = None
        return True
    except Exception as e:  # pragma: no cover - environment dependent
        _TF_IMPORT_ERROR = str(e)
        return False

import json
import joblib
import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, Tuple, Optional, List

from modules.preprocessing import check_image_corruption, format_class_name, CLASS_NAMES_38
from modules.feature_extraction import extract_features, FEATURE_NAMES
from modules.expert_rules import AgriculturalExpertSystem
from modules.database import save_prediction

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DISEASE_MODEL_PATH = os.path.join(BASE_DIR, "models", "plant_disease_model.tflite")
LEAF_MODEL_PATH = os.path.join(BASE_DIR, "models", "leaf_validation_model.keras")
CLASSES_PATH = os.path.join(BASE_DIR, "data", "class_names.json")
PIPELINE_PATH = os.path.join(BASE_DIR, "models", "disease_pipeline_optimized.pkl")
# Slim deployment artifact (NN guard + scaler + thresholds only, ~23MB).
# Used when the full 548MB training pipeline is not present (e.g. GitHub clone).
GUARD_PATH = os.path.join(BASE_DIR, "models", "inference_artifacts.pkl")

# Verified preprocessing contract for plant_disease_model.tflite
# (confirmed empirically: [0,1] scaling yields correct confident predictions;
#  [-1,1] scaling collapses every input to a single wrong class).
TFLITE_INPUT_SIZE = (224, 224)
TFLITE_NORMALIZATION = "scale_0_1"  # arr / 255.0
EXPECTED_NUM_CLASSES = 38
CONFIDENCE_THRESHOLD = 0.50
LEAF_THRESHOLD = 0.5


def _to_rgb_array(image_input) -> Optional[np.ndarray]:
    """Normalizes any supported input into an RGB uint8 numpy array."""
    if isinstance(image_input, (str, os.PathLike)):
        img = cv2.imread(str(image_input))
        if img is None:
            pil_temp = Image.open(str(image_input)).convert("RGB")
            return np.array(pil_temp)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if isinstance(image_input, Image.Image):
        return np.array(image_input.convert("RGB"))
    if isinstance(image_input, np.ndarray):
        img = image_input.copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        elif img.ndim == 3 and img.shape[2] == 3:
            # ndarray inputs are treated as RGB (consistent with the app,
            # which passes np.array(PIL_image.convert("RGB"))).
            pass
        else:
            return None
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        return img
    return None


class AgriGeniusPredictor:
    """Integrated predictor: leaf validation + single-engine disease inference."""

    def __init__(self,
                 tflite_path: str = DISEASE_MODEL_PATH,
                 leaf_model_path: str = LEAF_MODEL_PATH,
                 classes_path: str = CLASSES_PATH,
                 pipeline_path: str = PIPELINE_PATH):
        self.base_dir = BASE_DIR
        self.tflite_path = tflite_path
        self.leaf_model_path = leaf_model_path
        self.pipeline_path = pipeline_path

        self.class_names = self._load_classes(classes_path)
        if len(self.class_names) != EXPECTED_NUM_CLASSES:
            raise ValueError(
                f"class_names.json has {len(self.class_names)} classes; "
                f"expected {EXPECTED_NUM_CLASSES}.")

        self.pipeline = self._load_pipeline()
        self.expert_system = AgriculturalExpertSystem()

        # --- Single verified disease inference engine (TFLite) ---
        self._interpreter = None
        self._input_details = None
        self._output_details = None
        self._tflite_retry_attempted = False
        self._init_tflite()

        # --- Trained binary leaf validator (Keras MobileNetV2) ---
        self._leaf_model = None
        self._leaf_model_error = None
        self._leaf_retry_attempted = False
        self._init_leaf_model()

    # ------------------------------------------------------------------
    # Model loading / verification
    # ------------------------------------------------------------------

    def _load_classes(self, classes_path) -> List[str]:
        if os.path.exists(classes_path):
            try:
                with open(classes_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return list(CLASS_NAMES_38)

    def _load_pipeline(self) -> Dict[str, Any]:
        for path in (self.pipeline_path, GUARD_PATH):
            if os.path.exists(path):
                try:
                    return joblib.load(path)
                except Exception as e:
                    print(f"Error loading pipeline {path}: {e}")
        return {}

    def _init_tflite(self):
        """Loads the TFLite interpreter once and verifies tensor contract."""
        try:
            if not _ensure_tf():
                raise RuntimeError(f"tensorflow.lite is not available ({_TF_IMPORT_ERROR}).")
            interp = _TFLiteInterpreter(model_path=self.tflite_path)
            interp.allocate_tensors()
            in_d = interp.get_input_details()
            out_d = interp.get_output_details()
            if not in_d or not out_d:
                raise RuntimeError("TFLite model exposes no input/output tensors.")

            in_shape = list(in_d[0]["shape"])
            out_shape = list(out_d[0]["shape"])
            # Verify: input must be [batch, 224, 224, 3], output [batch, 38]
            if in_shape[-3:] != [224, 224, 3]:
                raise RuntimeError(f"Unexpected TFLite input shape {in_shape}")
            if out_shape[-1] != EXPECTED_NUM_CLASSES:
                raise RuntimeError(
                    f"TFLite output has {out_shape[-1]} classes, "
                    f"expected {EXPECTED_NUM_CLASSES}.")
            if len(self.class_names) != out_shape[-1]:
                raise RuntimeError("class_names.json length does not match model outputs.")

            self._interpreter = interp
            self._input_details = in_d[0]
            self._output_details = out_d[0]
            self.engine_name = "MobileNetV2 TFLite (plant_disease_model.tflite)"
        except Exception as e:
            self._interpreter = None
            self.engine_name = "UNAVAILABLE"
            print(f"[AgriGenius] TFLite disease model failed verification: {e}")

    def _init_leaf_model(self):
        """Loads the trained binary leaf validator (Keras MobileNetV2)."""
        try:
            if not _ensure_tf():
                raise RuntimeError(f"tensorflow is not available ({_TF_IMPORT_ERROR}).")
            if not os.path.exists(self.leaf_model_path):
                raise FileNotFoundError(self.leaf_model_path)
            with open(self.leaf_model_path, "rb") as f:
                head = f.read(4)
            if head != b"PK\x03\x04":
                raise ValueError("leaf_validation_model.keras is not a valid Keras zip archive.")
            self._leaf_model = _tf.keras.models.load_model(self.leaf_model_path)
        except Exception as e:
            self._leaf_model = None
            self._leaf_model_error = str(e)
            print(f"[AgriGenius] Leaf validator unavailable: {e}")

    # ------------------------------------------------------------------
    # TFLite tensor helpers (handles float + quantized tensors generically)
    # ------------------------------------------------------------------

    def _prepare_tflite_input(self, pil_img: Image.Image) -> np.ndarray:
        img = pil_img.convert("RGB").resize(TFLITE_INPUT_SIZE, Image.Resampling.BILINEAR)
        arr = np.array(img, dtype=np.float32)
        if TFLITE_NORMALIZATION == "scale_0_1":
            arr = arr / 255.0
        elif TFLITE_NORMALIZATION == "mobilenet_v2":
            arr = (arr / 127.5) - 1.0
        return np.expand_dims(arr, axis=0)

    def _quantize_input(self, batch: np.ndarray) -> np.ndarray:
        """Quantizes float input if the model's input tensor is quantized."""
        det = self._input_details
        dtype = det.get("dtype")
        if dtype in (np.float32, np.float16, np.float64):
            return batch.astype(np.float32)
        q = det.get("quantization", (0.0, 0))
        scale, zero_point = float(q[0]), int(q[1])
        qbatch = np.clip(np.round(batch / scale + zero_point), 0, 255).astype(dtype)
        return qbatch

    def _dequantize_output(self, raw: np.ndarray) -> np.ndarray:
        """Dequantizes output tensor if needed, then softmax-normalizes."""
        det = self._output_details
        dtype = det.get("dtype")
        if dtype not in (np.uint8, np.int8, np.int32, np.int16):
            probs = raw.astype(np.float32)
        else:
            q = det.get("quantization", (0.0, 0))
            scale, zero_point = float(q[0]), int(q[1])
            probs = (raw.astype(np.float32) - zero_point) * scale
        probs = np.clip(probs, 0.0, None)
        s = probs.sum()
        if s > 0:
            probs = probs / s
        return probs

    # ------------------------------------------------------------------
    # Stage 1: leaf validation (trained binary MobileNetV2)
    # ------------------------------------------------------------------

    def validate_leaf(self, image_input) -> Tuple[bool, float, str]:
        """
        Uses the trained MobileNetV2 binary leaf validator.
        The model was trained with class_names=["leaf", "non_leaf"] and a
        sigmoid output, so the raw output is P(non_leaf); we return
        P(leaf) = 1 - raw.
        """
        is_valid, msg = check_image_corruption(image_input)
        if not is_valid:
            return False, 0.0, msg

        if self._leaf_model is None:
            # One lazy retry: TF DLL init is flaky on Windows and the first
            # attempt at predictor construction can fail transiently.
            if not self._leaf_retry_attempted:
                self._leaf_retry_attempted = True
                self._init_leaf_model()
            if self._leaf_model is None:
                return False, 0.0, (
                    "Leaf validation model is unavailable or failed verification "
                    f"({self._leaf_model_error}). Prediction aborted - no heuristic "
                    "fallback is used to avoid fabricated probabilities.")

        img_rgb = _to_rgb_array(image_input)
        if img_rgb is None:
            return False, 0.0, "Unsupported image type."

        try:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # noqa: F401
            img = Image.fromarray(img_rgb).resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.array(img, dtype=np.float32)
            arr = preprocess_input(arr)  # scales to [-1, 1] for MobileNetV2
            prob_non_leaf = float(self._leaf_model.predict(
                np.expand_dims(arr, axis=0), verbose=0)[0][0])
            prob_leaf = 1.0 - prob_non_leaf
        except Exception as e:
            return False, 0.0, f"Leaf validation inference error: {e}"

        is_leaf = prob_leaf >= LEAF_THRESHOLD
        status = "Foliage verified: authentic plant leaf detected." if is_leaf \
            else "Non-leaf image detected by trained MobileNetV2 validator."
        return is_leaf, round(prob_leaf, 4), status

    # ------------------------------------------------------------------
    # Stage 3: single-engine disease inference
    # ------------------------------------------------------------------

    def _predict_disease(self, pil_img: Image.Image) -> np.ndarray:
        """Runs the single verified TFLite classifier. Raises on failure."""
        if self._interpreter is None and not self._tflite_retry_attempted:
            self._tflite_retry_attempted = True
            self._init_tflite()
        if self._interpreter is None:
            raise RuntimeError(
                "Disease classification model failed verification at startup; "
                "no alternative engine is used.")
        batch = self._prepare_tflite_input(pil_img)
        batch = self._quantize_input(batch)
        self._interpreter.set_tensor(self._input_details["index"], batch)
        self._interpreter.invoke()
        raw = self._interpreter.get_tensor(self._output_details["index"])
        probs = self._dequantize_output(raw[0])
        if probs.shape[0] != EXPECTED_NUM_CLASSES:
            raise RuntimeError(f"Model returned {probs.shape[0]} probabilities.")
        return probs.astype(np.float64)

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def predict(self, image_input, image_name: str = "uploaded_leaf.jpg") -> Dict[str, Any]:
        """Executes the full diagnostic pipeline."""
        # Step 1: trained leaf validation
        is_leaf, leaf_prob, leaf_msg = self.validate_leaf(image_input)
        if not is_leaf:
            save_prediction(
                image_name=image_name, crop="Non-Leaf",
                disease="Invalid Image (Non-Leaf)",
                confidence=float(leaf_prob), is_leaf=False,
                status="Rejected",
                warning_flag="Non-leaf image rejected by trained validator.")
            return {
                "success": False, "is_leaf": False,
                "leaf_probability": leaf_prob,
                "error_type": "NON_LEAF_DETECTED",
                "message": leaf_msg,
                "advice": "Please upload a clear, focused photograph of a crop leaf."
            }

        # Step 2: 29 handcrafted features (explainability + outlier guard)
        features = extract_features(image_input)
        if features is None or len(features) != 29:
            features = np.zeros(29, dtype=np.float64)

        img_rgb = _to_rgb_array(image_input)
        if img_rgb is None:
            return {"success": False, "is_leaf": True,
                    "message": "Invalid image format."}
        pil_img = Image.fromarray(img_rgb).convert("RGB")

        # Step 3: single verified disease engine
        try:
            probabilities = self._predict_disease(pil_img)
        except Exception as e:
            return {
                "success": False, "is_leaf": True,
                "leaf_probability": leaf_prob,
                "error_type": "MODEL_UNAVAILABLE",
                "message": f"Disease classifier error: {e}",
                "advice": "The verified disease model could not be loaded. "
                          "No substitute model was used."
            }

        # Top-3 candidates (class index -> class_names.json ordering)
        top3_indices = np.argsort(probabilities)[::-1][:3]
        top_candidates = []
        for idx in top3_indices:
            raw_cname = self.class_names[int(idx)]
            c_crop, c_disease = format_class_name(raw_cname)
            top_candidates.append({
                "class_name": raw_cname,
                "crop": c_crop,
                "disease": c_disease,
                "probability": round(float(probabilities[idx]) * 100, 2)
            })

        best = top_candidates[0]
        confidence = float(probabilities[int(top3_indices[0])])
        is_uncertain = confidence < CONFIDENCE_THRESHOLD

        # Step 4: calibrated outlier check (advisory only).
        # The nearest-neighbor guard was fitted on StandardScaler-transformed
        # features, so the incoming vector is always scaled first.
        nn_dist = None
        distance_threshold = None
        is_unfamiliar = False
        nearest_model = self.pipeline.get("nearest_model")
        feature_scaler = self.pipeline.get("feature_scaler")
        if nearest_model is not None and feature_scaler is not None:
            try:
                scaled_feat = feature_scaler.transform(features.reshape(1, -1))
                dists, _ = nearest_model.kneighbors(scaled_feat)
                nn_dist = float(dists[0][0])
                distance_threshold = float(self.pipeline.get("distance_threshold", 5.0))
                is_unfamiliar = nn_dist > distance_threshold
            except Exception:
                pass

        # Step 5: warnings
        warning_flags = []
        if is_unfamiliar:
            warning_flags.append(
                f"UNFAMILIAR LEAF: feature distance ({nn_dist:.2f}) exceeds "
                f"reference threshold ({distance_threshold:.2f}).")
        if is_uncertain:
            warning_flags.append(
                f"LOW CONFIDENCE: model confidence ({confidence*100:.1f}%) is "
                f"below the {CONFIDENCE_THRESHOLD*100:.0f}% decision threshold.")

        # Step 6: expert system
        expert_facts = {
            "class_name": best["class_name"],
            "crop": best["crop"],
            "disease": best["disease"],
            "is_healthy": "healthy" in best["class_name"].lower(),
            "confidence": confidence,
            "pathogen": self.expert_system.knowledge_base.get(
                best["class_name"], {}).get("pathogen", "Unknown")
        }
        expert_recommendation = self.expert_system.forward_chain(expert_facts)

        status_str = "Flagged Caution" if (is_unfamiliar or is_uncertain) else "Diagnosed"

        save_prediction(
            image_name=image_name, crop=best["crop"], disease=best["disease"],
            confidence=confidence, is_leaf=True, status=status_str,
            warning_flag="; ".join(warning_flags) if warning_flags else "None")

        return {
            "success": True,
            "is_leaf": True,
            "leaf_probability": leaf_prob,
            "leaf_model": "MobileNetV2 Binary Leaf Validator (Keras)",
            "crop": best["crop"],
            "disease": best["disease"],
            "class_name": best["class_name"],
            "confidence": round(confidence * 100, 2),
            "is_unfamiliar": is_unfamiliar,
            "is_uncertain": is_uncertain,
            "feature_distance": round(nn_dist, 4) if nn_dist is not None else None,
            "distance_threshold": round(distance_threshold, 4) if distance_threshold else None,
            "warning_flags": warning_flags,
            "top_candidates": top_candidates,
            "extracted_features": features,
            "engine_name": self.engine_name,
            "expert_recommendation": expert_recommendation
        }
