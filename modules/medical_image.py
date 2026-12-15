"""Medical Image Data Pipeline: PNG/JPG/JPEG/DICOM loading, synthetic phantoms, preprocessing, and NumPy fallback."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from sklearn.model_selection import train_test_split

try:
    import pydicom  # type: ignore

    PYDICOM_AVAILABLE = True
except Exception:
    pydicom = None  # type: ignore
    PYDICOM_AVAILABLE = False


MEDICAL_OPEN_DATASET_GUIDES = [
    {
        "name": "MedMNIST v2 (PneumoniaMNIST / OrganAMNIST / DermaMNIST)",
        "license": "CC BY 4.0 (De-identified educational benchmark)",
        "url": "https://medmnist.com/",
        "notes": "Pre-standardized 28x28 and 64x64 medical datasets suitable for rapid academic CNN labs.",
    },
    {
        "name": "Chest X-Ray Images (Pneumonia) - Kermany et al.",
        "license": "CC BY 4.0",
        "url": "https://data.mendeley.com/datasets/rscbjbr9sj/2",
        "notes": "De-identified pediatric chest X-ray PNGs organized in NORMAL / PNEUMONIA folders.",
    },
    {
        "name": "NIH ChestX-ray8 / Sample Subset",
        "license": "CC0 Public Domain",
        "url": "https://nihcc.app.box.com/v/ChestXray-NIHCC",
        "notes": "De-identified clinical chest radiographs for multi-label thoracic pathology research.",
    },
]


def load_image_from_bytes(
    file_bytes: bytes,
    filename: str,
    target_size: Tuple[int, int] = (64, 64),
    grayscale: bool = False,
) -> np.ndarray:
    """Load PNG/JPG/JPEG or optional DICOM (.dcm) bytes into a resized float32 array in [0, 255]."""
    lower = filename.lower()
    if lower.endswith(".dcm"):
        if not PYDICOM_AVAILABLE or pydicom is None:
            raise RuntimeError(
                "pydicom is not installed. Install pydicom or upload PNG/JPG/JPEG images."
            )
        ds = pydicom.dcmread(io.BytesIO(file_bytes))
        arr = ds.pixel_array.astype(np.float32)
        arr -= np.min(arr)
        max_val = np.max(arr)
        if max_val > 0:
            arr = (arr / max_val) * 255.0
        img = Image.fromarray(arr.astype(np.uint8))
    else:
        img = Image.open(io.BytesIO(file_bytes))

    img = img.convert("L" if grayscale else "RGB")
    img = img.resize(target_size, Image.Resampling.BILINEAR)
    arr_out = np.asarray(img, dtype=np.float32)
    if grayscale and arr_out.ndim == 2:
        arr_out = arr_out[..., np.newaxis]
    return arr_out


def generate_medical_phantom_dataset(
    preset: str = "Chest X-Ray Phantom (Normal vs Opacity)",
    samples_per_class: int = 40,
    image_size: int = 64,
    grayscale: bool = False,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate synthetic de-identified educational phantom medical images for CNN experiments."""
    rng = np.random.default_rng(random_state)
    images: List[np.ndarray] = []
    labels: List[int] = []

    if "Brain" in preset:
        class_names = ["Healthy Brain Phantom", "Tumor-Like Lesion Phantom"]
    else:
        class_names = ["Normal Lung Phantom", "Opacity Pattern Phantom"]

    for cls_idx in range(2):
        for _ in range(samples_per_class):
            img = Image.new("L", (image_size, image_size), color=18)
            draw = ImageDraw.Draw(img)

            if "Brain" in preset:
                # Outer skull & cortical structure
                margin = int(image_size * 0.12)
                draw.ellipse(
                    [margin, margin, image_size - margin, image_size - margin],
                    fill=75,
                    outline=200,
                    width=max(2, image_size // 24),
                )
                mid = image_size // 2
                draw.line([(mid, margin + 4), (mid, image_size - margin - 4)], fill=45, width=2)
                if cls_idx == 1:
                    cx = int(rng.uniform(0.32, 0.68) * image_size)
                    cy = int(rng.uniform(0.32, 0.68) * image_size)
                    r = int(rng.uniform(0.09, 0.17) * image_size)
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=225)
            else:
                # Thoracic ribs + left/right lung fields
                w, h = image_size, image_size
                draw.ellipse([int(w * 0.14), int(h * 0.16), int(w * 0.45), int(h * 0.84)], fill=55)
                draw.ellipse([int(w * 0.55), int(h * 0.16), int(w * 0.86), int(h * 0.84)], fill=55)
                draw.rectangle([int(w * 0.44), int(h * 0.15), int(w * 0.56), int(h * 0.86)], fill=145)
                for ry in np.linspace(h * 0.22, h * 0.78, 5):
                    draw.arc([int(w * 0.1), int(ry - 5), int(w * 0.9), int(ry + 12)], 190, 350, fill=125, width=1)
                if cls_idx == 1:
                    side = 0.30 if rng.random() < 0.5 else 0.70
                    cx = int(side * w + rng.normal(0, 2))
                    cy = int(rng.uniform(0.45, 0.72) * h)
                    rx = int(rng.uniform(0.09, 0.15) * w)
                    ry = int(rng.uniform(0.10, 0.18) * h)
                    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=190)

            img = img.filter(ImageFilter.GaussianBlur(radius=1.1))
            arr = np.asarray(img, dtype=np.float32)
            arr += rng.normal(0.0, 9.0, size=arr.shape)
            arr = np.clip(arr, 0.0, 255.0)
            if not grayscale:
                arr = np.stack([arr, arr, arr], axis=-1)
            else:
                arr = arr[..., np.newaxis]

            images.append(arr)
            labels.append(cls_idx)

    X = np.asarray(images, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    return X, y, class_names


def preprocess_image_batch(
    images: np.ndarray,
    labels: np.ndarray,
    norm_mode: str = "[0, 1]",
    val_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize and split image tensors into train and validation sets."""
    X = np.asarray(images, dtype=np.float32)
    if norm_mode == "[-1, 1]":
        X = (X / 127.5) - 1.0
    else:
        X = X / 255.0

    y = np.asarray(labels, dtype=int)
    stratify_arg = y if len(np.unique(y)) > 1 and np.min(np.bincount(y)) >= 2 else None
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=val_size, random_state=random_state, stratify=stratify_arg
    )
    return X_tr, X_val, y_tr, y_val


def numpy_image_classifier_fallback(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    epochs: int = 40,
    learning_rate: float = 0.01,
) -> Dict[str, Any]:
    """Pure-NumPy flattened-patch MLP fallback if TensorFlow is unavailable."""
    from core.numpy_nn import NumpyMLP

    X_tr_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)

    model = NumpyMLP(
        layer_dims=[X_tr_flat.shape[1], 64, 32, num_classes],
        hidden_activation="relu",
        output_activation="softmax",
        loss="cce",
        optimizer="adam",
        learning_rate=learning_rate,
        dropout_rate=0.2,
    )
    hist = model.fit(X_tr_flat, y_train, X_val_flat, y_val, epochs=epochs, batch_size=16)
    probs = model.predict_proba(X_val_flat)
    preds = np.argmax(probs, axis=1)
    return {
        "model": model,
        "params": model.count_parameters(),
        "train_time": hist["elapsed_sec"][-1] if hist["elapsed_sec"] else 0.0,
        "y_pred": preds,
        "y_prob": probs,
        "history": hist,
        "note": "NumPy MLP Fallback Classifier (TensorFlow unavailable).",
    }
