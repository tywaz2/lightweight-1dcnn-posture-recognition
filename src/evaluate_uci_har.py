#!/usr/bin/env python3
"""Evaluate a released Keras model or weights file on UCI-HAR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data_uci import load_uci_har
from model import CLASS_NAMES, build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/UCI HAR Dataset")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--model", default=None, help="Path to a full Keras .h5 model.")
    parser.add_argument("--weights", default=None, help="Path to a Keras weights file.")
    parser.add_argument("--out-dir", default="outputs/uci_eval")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--standardize", action="store_true")
    return parser.parse_args()


def load_model_for_eval(args: argparse.Namespace, input_shape: tuple[int, int]) -> tf.keras.Model:
    if args.model:
        return tf.keras.models.load_model(args.model)

    if not args.weights:
        raise ValueError("Pass either --model or --weights.")

    model = build_model(input_shape=input_shape, num_classes=len(CLASS_NAMES))
    model.load_weights(args.weights)
    return model


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _x_train, _y_train, x_test, y_test, _scaler = load_uci_har(
        data_dir=args.data_dir,
        download=args.download,
        standardize=args.standardize,
    )
    model = load_model_for_eval(args, input_shape=x_test.shape[1:])

    probabilities = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    metrics = {
        "accuracy_percent": round(accuracy_score(y_test, y_pred) * 100, 2),
        "macro_f1_percent": round(f1_score(y_test, y_pred, average="macro") * 100, 2),
        "standardize": bool(args.standardize),
        "model": args.model,
        "weights": args.weights,
    }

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
