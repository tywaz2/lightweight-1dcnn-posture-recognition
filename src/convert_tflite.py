#!/usr/bin/env python3
"""Convert the Keras model to FP32 and INT8 TensorFlow Lite files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from data_uci import load_uci_har
from model import CLASS_NAMES, build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/UCI HAR Dataset")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--model", default=None, help="Full Keras model path.")
    parser.add_argument("--weights", default=None, help="Weights path if --model is not used.")
    parser.add_argument("--out-dir", default="outputs/tflite")
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--representative-samples", type=int, default=200)
    return parser.parse_args()


def load_keras_model(args: argparse.Namespace, input_shape: tuple[int, int]) -> tf.keras.Model:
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

    x_train, _y_train, _x_test, _y_test, scaler = load_uci_har(
        data_dir=args.data_dir,
        download=args.download,
        standardize=args.standardize,
    )

    model = load_keras_model(args, input_shape=x_train.shape[1:])

    fp32_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    fp32_model = fp32_converter.convert()
    (out_dir / "model_1dcnn_fp32.tflite").write_bytes(fp32_model)

    sample_count = min(args.representative_samples, len(x_train))
    representative = x_train[:sample_count].astype(np.float32)

    def representative_data_gen():
        for sample in representative:
            yield [sample[None, ...]]

    int8_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    int8_converter.optimizations = [tf.lite.Optimize.DEFAULT]
    int8_converter.representative_dataset = representative_data_gen
    int8_converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    int8_converter.inference_input_type = tf.int8
    int8_converter.inference_output_type = tf.int8
    int8_model = int8_converter.convert()
    (out_dir / "model_1dcnn_int8.tflite").write_bytes(int8_model)

    if scaler is not None:
        np.savez(out_dir / "uci_scaler.npz", **scaler)

    print(f"Wrote {out_dir / 'model_1dcnn_fp32.tflite'}")
    print(f"Wrote {out_dir / 'model_1dcnn_int8.tflite'}")


if __name__ == "__main__":
    main()
