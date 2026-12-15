"""TensorFlow / Keras Engine for NeuroLab with graceful fallback."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import time
import numpy as np

try:
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf  # type: ignore

    TF_AVAILABLE = True
    TF_VERSION = getattr(tf, "__version__", "unknown")
    TF_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - fallback when TF unavailable
    tf = None  # type: ignore
    TF_AVAILABLE = False
    TF_VERSION = "unavailable"
    TF_ERROR = str(exc)


def get_tf_status() -> Dict[str, Any]:
    """Return TensorFlow runtime availability and hardware info."""
    if not TF_AVAILABLE or tf is None:
        return {
            "available": False,
            "version": "unavailable",
            "gpus": 0,
            "error": TF_ERROR,
        }
    try:
        gpus = len(tf.config.list_physical_devices("GPU"))
    except Exception:
        gpus = 0
    return {
        "available": True,
        "version": TF_VERSION,
        "gpus": gpus,
        "error": None,
    }


def _make_optimizer(name: str, lr: float):
    key = name.lower()
    if key in ("gd", "sgd", "minibatch_sgd"):
        return tf.keras.optimizers.SGD(learning_rate=lr)
    if key == "momentum":
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    if key == "rmsprop":
        return tf.keras.optimizers.RMSprop(learning_rate=lr)
    return tf.keras.optimizers.Adam(learning_rate=lr)


def _make_regularizer(l1_lambda: float, l2_lambda: float):
    if l1_lambda > 0 and l2_lambda > 0:
        return tf.keras.regularizers.l1_l2(l1=l1_lambda, l2=l2_lambda)
    if l1_lambda > 0:
        return tf.keras.regularizers.l1(l1_lambda)
    if l2_lambda > 0:
        return tf.keras.regularizers.l2(l2_lambda)
    return None


def _activation_layer(name: str):
    key = name.lower()
    if key == "leaky_relu":
        return tf.keras.layers.LeakyReLU(negative_slope=0.01)
    return tf.keras.layers.Activation(key)


def build_and_train_tf_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_layers: List[int],
    hidden_activation: str = "relu",
    output_activation: str = "sigmoid",
    task_type: str = "classification",
    num_classes: int = 2,
    optimizer: str = "adam",
    learning_rate: float = 0.005,
    epochs: int = 50,
    batch_size: int = 32,
    dropout_rate: float = 0.0,
    use_batchnorm: bool = False,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
    early_stopping: bool = True,
    patience: int = 8,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Build, compile, and train a Keras MLP/DNN and return history + predictions."""
    if not TF_AVAILABLE or tf is None:
        raise RuntimeError(f"TensorFlow is not available: {TF_ERROR}")

    tf.keras.utils.set_random_seed(random_state)
    reg = _make_regularizer(l1_lambda, l2_lambda)

    inputs = tf.keras.Input(shape=(X_train.shape[1],))
    x = inputs
    for units in hidden_layers:
        x = tf.keras.layers.Dense(units, kernel_regularizer=reg)(x)
        if use_batchnorm:
            x = tf.keras.layers.BatchNormalization()(x)
        x = _activation_layer(hidden_activation)(x)
        if dropout_rate > 0:
            x = tf.keras.layers.Dropout(dropout_rate)(x)

    if task_type == "regression":
        out_units = 1
        out_act = "linear"
        loss_fn = "mse"
        metrics_list = ["mae"]
    elif num_classes <= 2 and output_activation != "softmax":
        out_units = 1
        out_act = "sigmoid"
        loss_fn = "binary_crossentropy"
        metrics_list = ["accuracy"]
    else:
        out_units = num_classes
        out_act = "softmax"
        loss_fn = "sparse_categorical_crossentropy"
        metrics_list = ["accuracy"]

    outputs = tf.keras.layers.Dense(out_units, activation=out_act)(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=_make_optimizer(optimizer, learning_rate),
        loss=loss_fn,
        metrics=metrics_list,
    )

    callbacks = []
    if early_stopping:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=patience, restore_best_weights=True
            )
        )

    eff_batch = X_train.shape[0] if optimizer.lower() == "gd" else (1 if optimizer.lower() == "sgd" else batch_size)
    t0 = time.perf_counter()
    hist = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=max(1, int(eff_batch)),
        callbacks=callbacks,
        verbose=0,
    )
    elapsed = time.perf_counter() - t0

    raw_preds = model.predict(X_val, verbose=0)
    if task_type == "regression":
        y_pred = raw_preds.ravel()
    elif out_units == 1:
        y_pred = (raw_preds.ravel() >= 0.5).astype(int)
    else:
        y_pred = np.argmax(raw_preds, axis=1)

    metric_key = "mae" if task_type == "regression" else "accuracy"
    val_metric_key = f"val_{metric_key}"

    return {
        "model": model,
        "params": int(model.count_params()),
        "train_time": float(elapsed),
        "y_pred": y_pred,
        "y_prob": raw_preds,
        "history": {
            "epoch": list(range(1, len(hist.history["loss"]) + 1)),
            "train_loss": [float(v) for v in hist.history["loss"]],
            "val_loss": [float(v) for v in hist.history["val_loss"]],
            "train_metric": [float(v) for v in hist.history.get(metric_key, [])],
            "val_metric": [float(v) for v in hist.history.get(val_metric_key, [])],
        },
    }


def build_and_train_tf_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    architecture: str = "custom_cnn",
    epochs: int = 12,
    batch_size: int = 16,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.25,
    use_imagenet_weights: bool = True,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train a CNN from scratch or Transfer Learning model on image tensors (N, H, W, C)."""
    if not TF_AVAILABLE or tf is None:
        raise RuntimeError(f"TensorFlow is not available: {TF_ERROR}")

    tf.keras.utils.set_random_seed(random_state)
    input_shape = X_train.shape[1:]
    arch_key = architecture.lower()
    note = ""

    if arch_key == "custom_cnn":
        inputs = tf.keras.Input(shape=input_shape)
        x = tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu")(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)

        x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)

        x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        if dropout_rate > 0:
            x = tf.keras.layers.Dropout(dropout_rate)(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        model = tf.keras.Model(inputs, outputs)
        note = "Custom 3-block Conv2D CNN trained from scratch."
    else:
        # Transfer Learning: MobileNetV2 or ResNet50
        # Ensure 3 channels and minimum 32x32 input
        inputs = tf.keras.Input(shape=input_shape)
        x = inputs
        if input_shape[-1] == 1:
            x = tf.keras.layers.Concatenate()([x, x, x])
        if input_shape[0] < 32 or input_shape[1] < 32:
            x = tf.keras.layers.Resizing(32, 32)(x)

        backbone_shape = (max(32, input_shape[0]), max(32, input_shape[1]), 3)
        weights_arg = "imagenet" if use_imagenet_weights else None

        def _create_backbone(w_arg):
            if "resnet" in arch_key:
                return tf.keras.applications.ResNet50(
                    include_top=False, weights=w_arg, input_shape=backbone_shape
                )
            return tf.keras.applications.MobileNetV2(
                include_top=False, weights=w_arg, input_shape=backbone_shape
            )

        try:
            backbone = _create_backbone(weights_arg)
            note = f"{'ResNet50' if 'resnet' in arch_key else 'MobileNetV2'} transfer learning ({'ImageNet' if weights_arg else 'random init'} weights)."
        except Exception as dl_err:
            # Graceful offline fallback if ImageNet weights cannot be downloaded
            backbone = _create_backbone(None)
            note = (
                f"ImageNet weights unavailable offline ({type(dl_err).__name__}); "
                "used architecture with random initialization fallback."
            )

        backbone.trainable = False
        x = backbone(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        if dropout_rate > 0:
            x = tf.keras.layers.Dropout(dropout_rate)(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
    ]

    t0 = time.perf_counter()
    hist = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=max(1, min(batch_size, len(X_train))),
        callbacks=callbacks,
        verbose=0,
    )
    elapsed = time.perf_counter() - t0

    probs = model.predict(X_val, verbose=0)
    preds = np.argmax(probs, axis=1)

    return {
        "model": model,
        "params": int(model.count_params()),
        "train_time": float(elapsed),
        "y_pred": preds,
        "y_prob": probs,
        "note": note,
        "history": {
            "epoch": list(range(1, len(hist.history["loss"]) + 1)),
            "train_loss": [float(v) for v in hist.history["loss"]],
            "val_loss": [float(v) for v in hist.history["val_loss"]],
            "train_metric": [float(v) for v in hist.history.get("accuracy", [])],
            "val_metric": [float(v) for v in hist.history.get("val_accuracy", [])],
        },
    }
