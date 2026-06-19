#!/usr/bin/env python3
"""Train the lightweight 1D-CNN on the public UCI-HAR dataset."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data_uci import load_uci_har
from model import CLASS_NAMES, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/UCI HAR Dataset")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out-dir", default="outputs/uci_training")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--standardize",
        action="store_true",
        help="Apply train-set channel z-score normalization before training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_test, y_test, scaler = load_uci_har(
        data_dir=args.data_dir,
        download=args.download,
        standardize=args.standardize,
    )

    if scaler is not None:
        np.savez(out_dir / "uci_scaler.npz", **scaler)

    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes=len(CLASS_NAMES))

    model = build_model(input_shape=x_train.shape[1:], num_classes=len(CLASS_NAMES))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    checkpoint_path = out_dir / "weights_1dcnn.weights.h5"
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train,
        y_train_cat,
        validation_split=args.validation_split,
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    if checkpoint_path.exists():
        model.load_weights(checkpoint_path)

    probabilities = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    metrics = {
        "accuracy_percent": round(acc * 100, 2),
        "macro_f1_percent": round(macro_f1 * 100, 2),
        "params": int(model.count_params()),
        "classes": CLASS_NAMES,
        "input_shape": list(x_train.shape[1:]),
        "standardize": bool(args.standardize),
        "seed": args.seed,
    }

    model.save(out_dir / "model_1dcnn_fp32.h5")
    pd.DataFrame(history.history).to_csv(out_dir / "training_history.csv", index=False)
    pd.DataFrame({"y_true": y_test, "y_pred": y_pred}).to_csv(out_dir / "uci_predictions.csv", index=False)
    pd.DataFrame(confusion_matrix(y_test, y_pred), index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        out_dir / "uci_confusion_matrix.csv"
    )
    (out_dir / "uci_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "classification_report.json").write_text(
        json.dumps(
            classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True),
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
