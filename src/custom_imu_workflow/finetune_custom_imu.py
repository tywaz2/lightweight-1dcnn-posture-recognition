#!/usr/bin/env python3
"""Fine-tune the released model on local processed IMU windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import CLASS_NAMES, build_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--scaler", default=None, help="Optional mean/std .npz to apply before fine-tuning.")
    parser.add_argument("--out-dir", default="outputs/self_finetune")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    return parser.parse_args()


def load_model(args: argparse.Namespace, input_shape: tuple[int, int]) -> tf.keras.Model:
    if args.model:
        return tf.keras.models.load_model(args.model)
    if not args.weights:
        raise ValueError("Pass either --model or --weights.")
    model = build_model(input_shape=input_shape, num_classes=len(CLASS_NAMES))
    model.load_weights(args.weights)
    return model


def apply_scaler(x: np.ndarray, scaler_path: str | None) -> np.ndarray:
    if not scaler_path:
        return x.astype(np.float32)
    scaler = np.load(scaler_path)
    mean = scaler["mean"].astype(np.float32)
    std = scaler["std"].astype(np.float32)
    return ((x - mean) / std).astype(np.float32)


def load_split(data_dir: Path, split: str, scaler_path: str | None) -> tuple[np.ndarray, np.ndarray]:
    x = np.load(data_dir / f"X_{split}.npy").astype(np.float32)
    y = np.load(data_dir / f"y_{split}.npy").astype(np.int64)
    return apply_scaler(x, scaler_path), y


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_split(data_dir, "train", args.scaler)
    x_val, y_val = load_split(data_dir, "val", args.scaler)
    x_test, y_test = load_split(data_dir, "test", args.scaler)

    model = load_model(args, input_shape=x_train.shape[1:])
    class_values = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=class_values, y=y_train)
    class_weight = dict(zip(class_values.tolist(), weights.tolist()))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    probabilities = model.predict(x_test, batch_size=32, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)
    metrics = {
        "accuracy_percent": round(accuracy_score(y_test, y_pred) * 100, 2),
        "macro_f1_percent": round(f1_score(y_test, y_pred, average="macro") * 100, 2),
        "samples": int(len(y_test)),
        "scaler": args.scaler,
    }

    pd.DataFrame(history.history).to_csv(out_dir / "finetune_history.csv", index=False)
    pd.DataFrame({"y_true": y_test, "y_pred": y_pred}).to_csv(out_dir / "finetuned_predictions.csv", index=False)
    pd.DataFrame(confusion_matrix(y_test, y_pred), index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        out_dir / "finetuned_confusion_matrix.csv"
    )
    model.save(out_dir / "model_self_finetuned.h5")
    (out_dir / "finetuned_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "classification_report.json").write_text(
        json.dumps(
            classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0),
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
