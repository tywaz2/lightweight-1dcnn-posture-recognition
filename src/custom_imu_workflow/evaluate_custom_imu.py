#!/usr/bin/env python3
"""Evaluate the released model on local processed IMU windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import CLASS_NAMES, build_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--scaler", default=None, help="Optional mean/std .npz to apply before inference.")
    parser.add_argument("--out-dir", default="outputs/self_direct")
    parser.add_argument("--batch-size", type=int, default=32)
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


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_test = np.load(data_dir / "X_test.npy").astype(np.float32)
    y_test = np.load(data_dir / "y_test.npy").astype(np.int64)
    x_test = apply_scaler(x_test, args.scaler)

    model = load_model(args, input_shape=x_test.shape[1:])
    probabilities = model.predict(x_test, batch_size=args.batch_size, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    metrics = {
        "accuracy_percent": round(accuracy_score(y_test, y_pred) * 100, 2),
        "macro_f1_percent": round(f1_score(y_test, y_pred, average="macro") * 100, 2),
        "samples": int(len(y_test)),
        "scaler": args.scaler,
    }

    pd.DataFrame({"y_true": y_test, "y_pred": y_pred}).to_csv(out_dir / "self_predictions.csv", index=False)
    pd.DataFrame(confusion_matrix(y_test, y_pred), index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        out_dir / "self_confusion_matrix.csv"
    )
    (out_dir / "self_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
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
