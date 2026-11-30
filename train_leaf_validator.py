"""
AgriGenius - Leaf / Non-Leaf Validator Training
================================================
Trains the binary MobileNetV2 leaf validator described in the project
notebook (Unit 8):

- Positive class "leaf"    : real PlantVillage leaf images
                             (data/plantvillage/color/<Class>/...)
- Negative class "non_leaf": CIFAR-10 images (generic non-botanical objects)

Architecture (matches notebook CELL 103):
    MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))
    -> GlobalAveragePooling2D -> Dropout(0.3) -> Dense(1, sigmoid)

Training is done as a linear probe on frozen ImageNet embeddings
(GAP features computed once), then the trained head is assembled into the
full Keras model and saved to models/leaf_validation_model.keras.

Class mapping (verified, not assumed):
    image_dataset_from_directory(class_names=["leaf", "non_leaf"])
    -> label 0 = leaf, label 1 = non_leaf
    -> sigmoid output = P(non_leaf); P(leaf) = 1 - output.
    modules/prediction.py uses exactly this convention.

Outputs:
    models/leaf_validation_model.keras
    outputs/results/leaf_validator_evaluation.json
"""

import os
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from modules.preprocessing import CLASS_NAMES_38
from train_and_evaluate import build_dataset_manifest, stratified_path_split, DATASET_DIR

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 64
MAX_LEAF_PER_CLASS = 60      # cap leaf images per class for speed
MAX_NONLEAF = 6000           # CIFAR-10 negatives

os.makedirs("models", exist_ok=True)
os.makedirs("outputs/results", exist_ok=True)


def collect_leaf_paths():
    """Returns (train_paths, val_paths, test_paths) of leaf images."""
    manifest = build_dataset_manifest()
    p_train, p_val, p_test, *_ = stratified_path_split(manifest)

    # Cap per class to keep training fast; deterministic subsample.
    def cap(paths):
        rng = np.random.RandomState(SEED)
        by_class = {}
        for p in paths:
            by_class.setdefault(os.path.basename(os.path.dirname(p)), []).append(p)
        out = []
        for c in sorted(by_class):
            lst = sorted(by_class[c])
            if len(lst) > MAX_LEAF_PER_CLASS:
                idx = rng.choice(len(lst), MAX_LEAF_PER_CLASS, replace=False)
                lst = [lst[i] for i in sorted(idx)]
            out.extend(lst)
        return out

    return cap(p_train), cap(p_val), cap(p_test)


def load_cifar10():
    """Downloads CIFAR-10 via torchvision and returns (x_train_uint8, x_test_uint8)."""
    import torchvision.datasets as datasets
    root = os.path.join("data", "cifar10")
    train = datasets.CIFAR10(root=root, train=True, download=True)
    test = datasets.CIFAR10(root=root, train=False, download=True)
    x_train = train.data  # list/ndarray of PIL? torchvision returns numpy via .data
    x_test = test.data
    return np.asarray(x_train), np.asarray(x_test)


def image_to_batch(paths):
    """Loads image paths -> preprocessed float32 array [N,224,224,3]."""
    import cv2
    out = np.empty((len(paths), 224, 224, 3), dtype=np.float32)
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        out[i] = img.astype(np.float32)
    return preprocess_input(out)


def main():
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    leaf_train, leaf_val, leaf_test = collect_leaf_paths()
    print(f"Leaf images: train={len(leaf_train)} val={len(leaf_val)} test={len(leaf_test)}")

    x_cifar_train, x_cifar_test = load_cifar10()
    rng = np.random.RandomState(SEED)
    tr_idx = rng.choice(len(x_cifar_train), size=min(MAX_NONLEAF, len(x_cifar_train)), replace=False)
    te_idx = rng.choice(len(x_cifar_test), size=min(2000, len(x_cifar_test)), replace=False)
    cifar_train = x_cifar_train[tr_idx]
    cifar_test = x_cifar_test[te_idx]
    print(f"Non-leaf CIFAR-10: train={len(cifar_train)} test={len(cifar_test)}")

    # Build datasets: label 0 = leaf, 1 = non_leaf (sigmoid -> P(non_leaf))
    leaf_tr = image_to_batch(leaf_train)
    leaf_va = image_to_batch(leaf_val)
    leaf_te = image_to_batch(leaf_test)
    # CIFAR-10 is 32x32; resize to 224x224
    import cv2
    cifar_tr_224 = np.empty((len(cifar_train), 224, 224, 3), dtype=np.float32)
    for i, im in enumerate(cifar_train):
        cifar_tr_224[i] = cv2.resize(np.asarray(im), IMG_SIZE, interpolation=cv2.INTER_LINEAR)
    cifar_tr_224 = preprocess_input(cifar_tr_224)
    cifar_te_224 = np.empty((len(cifar_test), 224, 224, 3), dtype=np.float32)
    for i, im in enumerate(cifar_test):
        cifar_te_224[i] = cv2.resize(np.asarray(im), IMG_SIZE, interpolation=cv2.INTER_LINEAR)
    cifar_te_224 = preprocess_input(cifar_te_224)

    X_train = np.concatenate([leaf_tr, cifar_tr_224], axis=0)
    y_train = np.concatenate([np.zeros(len(leaf_tr), np.float32),
                              np.ones(len(cifar_tr_224), np.float32)])
    X_val = np.concatenate([leaf_va, cifar_te_224[:1000]], axis=0)
    y_val = np.concatenate([np.zeros(len(leaf_va), np.float32),
                            np.ones(min(1000, len(cifar_te_224)), np.float32)])
    X_test = np.concatenate([leaf_te, cifar_te_224[1000:]], axis=0)
    y_test = np.concatenate([np.zeros(len(leaf_te), np.float32),
                             np.ones(len(cifar_te_224) - 1000, np.float32)])

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Frozen embedding extractor
    base = MobileNetV2(weights="imagenet", include_top=False,
                       pooling="avg", input_shape=(224, 224, 3))
    base.trainable = False

    t0 = time.time()
    print("Extracting frozen embeddings (this is the slow one-time step)...")
    emb_train = base.predict(X_train, batch_size=BATCH_SIZE, verbose=0)
    emb_val = base.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
    emb_test = base.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    print(f"Embeddings done in {time.time()-t0:.0f}s "
          f"(dim={emb_train.shape[1]})")

    # Train linear head on embeddings
    head = models.Sequential([
        layers.Dense(1, activation="sigmoid", input_shape=(emb_train.shape[1],))
    ])
    head.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                 loss="binary_crossentropy", metrics=["accuracy"])
    head.fit(emb_train, y_train, validation_data=(emb_val, y_val),
             epochs=30, batch_size=256, verbose=1)

    # Assemble full Keras model identical to notebook architecture
    leaf_model = models.Sequential([
        base,
        layers.Dropout(0.3),
        head
    ])
    leaf_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                       loss="binary_crossentropy", metrics=["accuracy"])

    # Evaluate on held-out test
    p = leaf_model.predict(X_test, batch_size=BATCH_SIZE, verbose=0).ravel()
    y_pred = (p >= 0.5).astype(int)  # 1 = non_leaf
    acc = accuracy_score(y_test.astype(int), y_pred)
    report = classification_report(y_test.astype(int), y_pred,
                                   target_names=["leaf", "non_leaf"],
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test.astype(int), y_pred).tolist()

    # Sanity check on project sample images: leaves should score LOW raw output
    sample_check = {}
    sdir = os.path.join("data", "test_samples")
    import cv2
    for fname in sorted(os.listdir(sdir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = cv2.imread(os.path.join(sdir, fname))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        arr = preprocess_input(img.astype(np.float32)[None])
        raw = float(leaf_model.predict(arr, verbose=0)[0][0])
        sample_check[fname] = {"p_non_leaf": round(raw, 4),
                               "verdict": "non_leaf" if raw >= 0.5 else "leaf"}

    leaf_model.save("models/leaf_validation_model.keras")

    metrics = {
        "model": "MobileNetV2 binary leaf validator (frozen ImageNet base + sigmoid head)",
        "class_mapping": {"0": "leaf", "1": "non_leaf"},
        "sigmoid_output": "P(non_leaf); P(leaf) = 1 - output",
        "train_images": {"leaf": int(len(leaf_tr)), "non_leaf": int(len(cifar_tr_224))},
        "test_images": {"leaf": int(len(leaf_te)), "non_leaf": int(len(cifar_te_224) - 1000)},
        "test_accuracy": float(acc),
        "classification_report": report,
        "confusion_matrix": cm,
        "sample_predictions": sample_check,
    }
    with open("outputs/results/leaf_validator_evaluation.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nLeaf validator test accuracy: {acc*100:.2f}%")
    print(classification_report(y_test.astype(int), y_pred,
                                target_names=["leaf", "non_leaf"]))
    print("Sample predictions:", json.dumps(sample_check, indent=1))
    print("Saved models/leaf_validation_model.keras")


if __name__ == "__main__":
    main()
