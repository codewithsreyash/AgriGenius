"""Lightweight multiprocessing workers for feature extraction.
Kept free of sklearn/matplotlib imports so spawn workers stay small."""
import cv2
import numpy as np

from modules.feature_extraction import extract_features


def cv2_imread_rgb(path):
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def augment_variants(img_rgb):
    """Train-time augmentation: hflip + brightness jitter."""
    variants = [np.ascontiguousarray(img_rgb[:, ::-1, :])]
    for factor in (0.75, 1.30):
        variants.append(np.clip(img_rgb.astype(np.float32) * factor,
                                0, 255).astype(np.uint8))
    return variants


def extract_worker(arg):
    """Returns (idx, [feature vectors]) for one image path."""
    idx, path, do_aug = arg
    img = cv2_imread_rgb(path)
    if img is None:
        return idx, []
    feats = [extract_features(img)]
    if do_aug:
        for var in augment_variants(img):
            f = extract_features(var)
            if f is not None:
                feats.append(f)
    return idx, [f for f in feats if f is not None]
