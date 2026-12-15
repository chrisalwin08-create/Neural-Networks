"""Numerical data loading, preprocessing, and sample dataset generators."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import io
import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
    make_circles,
    make_moons,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


SAMPLE_DATASETS: Dict[str, Dict[str, str]] = {
    "Breast Cancer Wisconsin (Binary)": {
        "task": "classification",
        "description": "569 clinical FNA samples, 30 numeric cell-nuclei features, Benign vs Malignant.",
    },
    "Iris Flowers (Multiclass)": {
        "task": "classification",
        "description": "150 samples, 4 sepal/petal features across 3 Iris species.",
    },
    "Wine Cultivars (Multiclass)": {
        "task": "classification",
        "description": "178 chemical analysis samples, 13 features across 3 wine cultivars.",
    },
    "Diabetes Progression (Regression)": {
        "task": "regression",
        "description": "442 patient records, 10 physiological features predicting disease progression.",
    },
    "Two Moons (Non-Linear Binary)": {
        "task": "classification",
        "description": "300 2D interleaving half-circles ideal for testing MLP vs Perceptron.",
    },
    "Concentric Circles (Non-Linear Binary)": {
        "task": "classification",
        "description": "300 2D nested rings requiring hidden non-linear representations.",
    },
    "3-Class Spiral (Deep Non-Linear)": {
        "task": "classification",
        "description": "360 2D spiral points ideal for Shallow vs Deep Network experiments.",
    },
    "XOR Logic Gate (Classic Non-Linear)": {
        "task": "classification",
        "description": "200 noisy XOR samples demonstrating Perceptron failure vs MLP success.",
    },
}


def load_sample_dataset(name: str, random_state: int = 42) -> Tuple[pd.DataFrame, str, str]:
    """Return (DataFrame, target_column, suggested_task_type)."""
    rng = np.random.default_rng(random_state)

    if name == "Breast Cancer Wisconsin (Binary)":
        data = load_breast_cancer(as_frame=True)
        df = data.frame.copy()
        return df, "target", "classification"

    if name == "Iris Flowers (Multiclass)":
        data = load_iris(as_frame=True)
        df = data.frame.copy()
        return df, "target", "classification"

    if name == "Wine Cultivars (Multiclass)":
        data = load_wine(as_frame=True)
        df = data.frame.copy()
        return df, "target", "classification"

    if name == "Diabetes Progression (Regression)":
        data = load_diabetes(as_frame=True)
        df = data.frame.copy()
        return df, "target", "regression"

    if name == "Two Moons (Non-Linear Binary)":
        X, y = make_moons(n_samples=300, noise=0.18, random_state=random_state)
        df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "target": y})
        return df, "target", "classification"

    if name == "Concentric Circles (Non-Linear Binary)":
        X, y = make_circles(n_samples=300, noise=0.1, factor=0.45, random_state=random_state)
        df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "target": y})
        return df, "target", "classification"

    if name == "3-Class Spiral (Deep Non-Linear)":
        n_per_class = 120
        X_list, y_list = [], []
        for c in range(3):
            r = np.linspace(0.1, 1.0, n_per_class)
            t = np.linspace(c * 4.0, (c + 1) * 4.0, n_per_class) + rng.normal(0, 0.22, n_per_class)
            X_list.append(np.c_[r * np.sin(t), r * np.cos(t)])
            y_list.append(np.full(n_per_class, c, dtype=int))
        X = np.vstack(X_list)
        y = np.concatenate(y_list)
        df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "target": y})
        return df, "target", "classification"

    if name == "XOR Logic Gate (Classic Non-Linear)":
        centers = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        labels = np.array([0, 1, 1, 0])
        X_parts, y_parts = [], []
        for pt, lbl in zip(centers, labels):
            pts = pt + rng.normal(0.0, 0.14, size=(50, 2))
            X_parts.append(pts)
            y_parts.append(np.full(50, lbl, dtype=int))
        X = np.vstack(X_parts)
        y = np.concatenate(y_parts)
        df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "target": y})
        return df, "target", "classification"

    raise ValueError(f"Unknown sample dataset: {name}")


def parse_uploaded_tabular(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Parse CSV or Excel file bytes into a pandas DataFrame."""
    lower = filename.lower()
    buf = io.BytesIO(file_bytes)
    if lower.endswith(".csv"):
        return pd.read_csv(buf)
    if lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(buf)
    raise ValueError("Unsupported file format. Please upload a .csv or .xlsx/.xls file.")


def infer_task_type(series: pd.Series) -> str:
    """Heuristically infer classification vs regression from target series."""
    if series.dtype == object or str(series.dtype) == "category" or series.dtype == bool:
        return "classification"
    n_unique = series.dropna().nunique()
    if n_unique <= 15 and pd.api.types.is_integer_dtype(series.dropna()):
        return "classification"
    if n_unique <= 10:
        return "classification"
    return "regression"


def handle_missing_values(df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
    """Clean missing values using drop, mean, median, or mode imputation."""
    cleaned = df.copy()
    if strategy == "drop":
        return cleaned.dropna().reset_index(drop=True)

    for col in cleaned.columns:
        if not cleaned[col].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(cleaned[col]):
            if strategy == "median":
                fill_val = cleaned[col].median()
            elif strategy == "mode":
                modes = cleaned[col].mode()
                fill_val = modes.iloc[0] if not modes.empty else 0.0
            else:
                fill_val = cleaned[col].mean()
            cleaned[col] = cleaned[col].fillna(fill_val)
        else:
            modes = cleaned[col].mode()
            fill_val = modes.iloc[0] if not modes.empty else "missing"
            cleaned[col] = cleaned[col].fillna(fill_val)
    return cleaned


def prepare_tabular_dataset(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    missing_strategy: str = "mean",
    scaling: str = "standard",
    test_size: float = 0.2,
    task_type: Optional[str] = None,
    random_state: int = 42,
    dataset_name: str = "Custom Dataset",
) -> Dict[str, Any]:
    """Run full preprocessing pipeline and return structured train/test dictionary."""
    if not feature_cols:
        raise ValueError("Please select at least one feature column.")
    if target_col in feature_cols:
        raise ValueError("Target column cannot also be in feature columns.")

    sub = df[feature_cols + [target_col]].copy()
    sub = handle_missing_values(sub, strategy=missing_strategy)
    if len(sub) < 10:
        raise ValueError("Dataset has fewer than 10 valid rows after cleaning.")

    inferred_task = task_type or infer_task_type(sub[target_col])

    # Encode categorical features safely
    X_df = sub[feature_cols].copy()
    cat_cols = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    if cat_cols:
        X_df = pd.get_dummies(X_df, columns=cat_cols, drop_first=False, dtype=float)
    X = X_df.to_numpy(dtype=float)
    processed_feature_names = list(X_df.columns)

    y_raw = sub[target_col]
    class_names: List[str] = []
    if inferred_task == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str) if y_raw.dtype == object else y_raw)
        class_names = [str(c) for c in le.classes_]
        num_classes = len(class_names)
        stratify_arg = y if np.min(np.bincount(y)) >= 2 else None
    else:
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        if np.isnan(y).any():
            valid_mask = ~np.isnan(y)
            X = X[valid_mask]
            y = y[valid_mask]
        num_classes = 1
        stratify_arg = None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(random_state), stratify=stratify_arg
    )

    scaler_obj = None
    if scaling == "minmax":
        scaler_obj = MinMaxScaler()
        X_train = scaler_obj.fit_transform(X_train)
        X_test = scaler_obj.transform(X_test)
    elif scaling == "standard":
        scaler_obj = StandardScaler()
        X_train = scaler_obj.fit_transform(X_train)
        X_test = scaler_obj.transform(X_test)

    return {
        "dataset_name": dataset_name,
        "modality": "numerical",
        "task_type": inferred_task,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": processed_feature_names,
        "target_name": target_col,
        "num_features": int(X_train.shape[1]),
        "num_classes": int(num_classes),
        "class_names": class_names,
        "scaling": scaling,
        "missing_strategy": missing_strategy,
        "n_samples": int(len(X)),
        "raw_df": sub,
    }
