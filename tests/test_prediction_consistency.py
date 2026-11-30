"""
AgriGenius - Prediction Consistency & Integrity Tests
======================================================
Verifies:
1. Same image predicted 5 times -> identical class & probabilities.
2. A single verified inference engine is used (engine_name constant).
3. Predicted class maps correctly through class_names.json / CLASS_NAMES_38.
4. Identical images produce identical 29-feature vectors.
5. All supplied sample images produce well-formed predictions.
6. Non-leaf images are rejected by the trained validator.
7. Invalid/corrupted images are handled gracefully.
"""

import os
import sys
import json
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.prediction import AgriGeniusPredictor
from modules.feature_extraction import extract_features, FEATURE_NAMES
from modules.preprocessing import CLASS_NAMES_38, check_image_corruption

SAMPLE_DIR = os.path.join("data", "test_samples")

LEAF_SAMPLES = [
    "sample_apple_scab.jpg",
    "sample_corn_common_rust.jpg",
    "sample_pepper_bacterial_spot.jpg",
    "sample_tomato_healthy.jpg",
    "sample_tomato_late_blight.jpg",
]
NON_LEAF_SAMPLES = [
    "sample_non_leaf_object.jpg",
    "sample_non_leaf_pattern.jpg",
]

EXPECTED_LABELS = {
    "sample_apple_scab.jpg": "Apple___Apple_scab",
    "sample_corn_common_rust.jpg": "Corn_(maize)___Common_rust_",
    "sample_pepper_bacterial_spot.jpg": "Pepper,_bell___Bacterial_spot",
    "sample_tomato_healthy.jpg": "Tomato___healthy",
    "sample_tomato_late_blight.jpg": "Tomato___Late_blight",
}


@pytest.fixture(scope="module")
def predictor():
    return AgriGeniusPredictor()


def _load_sample(name):
    return Image.open(os.path.join(SAMPLE_DIR, name)).convert("RGB")


# ---------------------------------------------------------------------------
# 1-3. Determinism, single engine, class mapping
# ---------------------------------------------------------------------------

class TestPredictionConsistency:
    def test_same_image_five_times_identical(self, predictor):
        img = _load_sample("sample_apple_scab.jpg")
        results = [predictor.predict(np.array(img), image_name="t.jpg")
                   for _ in range(5)]
        assert all(r["success"] for r in results)
        classes = {r["class_name"] for r in results}
        assert len(classes) == 1, f"Inconsistent classes: {classes}"
        probs = [tuple(c["probability"] for c in r["top_candidates"]) for r in results]
        for p in probs[1:]:
            assert np.allclose(p, probs[0], atol=1e-4), \
                f"Probability drift across runs: {probs}"

    def test_single_verified_engine(self, predictor):
        img = _load_sample("sample_tomato_healthy.jpg")
        r = predictor.predict(np.array(img), image_name="t.jpg")
        assert r["success"]
        assert "TFLite" in r["engine_name"], \
            f"Unexpected engine: {r['engine_name']}"
        # Engine name must not vary across calls
        r2 = predictor.predict(np.array(img), image_name="t2.jpg")
        assert r2["engine_name"] == r["engine_name"]

    def test_class_mapping_correct(self, predictor):
        with open("data/class_names.json", encoding="utf-8") as f:
            class_names = json.load(f)
        assert class_names == CLASS_NAMES_38
        img = _load_sample("sample_tomato_late_blight.jpg")
        r = predictor.predict(np.array(img), image_name="t.jpg")
        assert r["success"]
        # top candidate index must map back to the same class name
        assert r["class_name"] in class_names
        assert r["class_name"] == r["top_candidates"][0]["class_name"]

    def test_expected_labels_on_samples(self, predictor):
        for fname, expected in EXPECTED_LABELS.items():
            img = _load_sample(fname)
            r = predictor.predict(np.array(img), image_name=fname)
            assert r["success"], f"{fname} failed: {r.get('message')}"
            assert r["class_name"] == expected, \
                f"{fname}: predicted {r['class_name']}, expected {expected}"


# ---------------------------------------------------------------------------
# 4-5. Feature extraction determinism
# ---------------------------------------------------------------------------

class TestFeatureExtraction:
    def test_identical_images_identical_features(self):
        img = _load_sample("sample_apple_scab.jpg")
        arr = np.array(img)
        f1 = extract_features(arr)
        f2 = extract_features(arr.copy())
        f3 = extract_features(Image.open(os.path.join(SAMPLE_DIR, "sample_apple_scab.jpg")).convert("RGB"))
        assert f1 is not None and f2 is not None and f3 is not None
        assert len(f1) == 29
        np.testing.assert_array_equal(f1, f2)
        np.testing.assert_allclose(f1, f3, atol=1e-8)

    def test_feature_names_length(self):
        assert len(FEATURE_NAMES) == 29

    def test_feature_ranges(self):
        img = _load_sample("sample_corn_common_rust.jpg")
        f = extract_features(np.array(img))
        # cv2.normalize default is NORM_L2 -> each channel's histogram has
        # unit L2 norm (this matches the notebook's feature extractor exactly)
        for ch in range(3):
            hist = f[ch * 8:(ch + 1) * 8]
            assert abs(np.sqrt((hist ** 2).sum()) - 1.0) < 1e-6
        assert np.all(np.isfinite(f))


# ---------------------------------------------------------------------------
# 6. Non-leaf rejection
# ---------------------------------------------------------------------------

class TestNonLeafRejection:
    @pytest.mark.parametrize("fname", NON_LEAF_SAMPLES)
    def test_non_leaf_rejected(self, predictor, fname):
        img = _load_sample(fname)
        r = predictor.predict(np.array(img), image_name=fname)
        assert not r["success"]
        assert r["is_leaf"] is False
        assert r["error_type"] == "NON_LEAF_DETECTED"


# ---------------------------------------------------------------------------
# 7. Invalid / corrupted images
# ---------------------------------------------------------------------------

class TestInvalidImages:
    def test_corrupted_bytes(self, predictor, tmp_path):
        bad = tmp_path / "corrupt.jpg"
        bad.write_bytes(b"not an image at all" * 100)
        r = predictor.predict(str(bad), image_name="corrupt.jpg")
        assert not r["success"]

    def test_missing_file(self, predictor):
        r = predictor.predict("does/not/exist.jpg", image_name="missing.jpg")
        assert not r["success"]

    def test_tiny_image(self, predictor):
        tiny = np.zeros((4, 4, 3), dtype=np.uint8)
        r = predictor.predict(tiny, image_name="tiny.png")
        assert not r["success"]

    def test_empty_array(self, predictor):
        r = predictor.predict(np.array([]), image_name="empty.npy")
        assert not r["success"]
