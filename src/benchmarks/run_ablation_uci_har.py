#!/usr/bin/env python3
import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling1D,
    Input,
    MaxPool1D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical


CLASSES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

SIGNAL_NAMES = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def grab_filenames(data_dir, partition):
    suffix = "train" if partition == "train" else "test"
    signal_dir = Path(data_dir) / partition / "Inertial Signals"
    files = [f"{name}_{suffix}.txt" for name in SIGNAL_NAMES]
    missing = [file for file in files if not (signal_dir / file).exists()]
    if missing:
        raise FileNotFoundError(f"Missing UCI-HAR signal files: {missing}")
    return files


def load_x_files(data_dir, partition, files):
    data = []
    for file in files:
        path = Path(data_dir) / partition / "Inertial Signals" / file
        txt = pd.read_csv(path, header=None, sep=r"\s+", dtype=np.float32)
        data.append(txt.values)
    return np.dstack(data)


def load_y_files(data_dir, partition):
    path = Path(data_dir) / partition / f"y_{partition}.txt"
    return pd.read_csv(path, header=None).values.astype(np.int64)


def load_files(data_dir, partition):
    files = grab_filenames(data_dir, partition)
    x = load_x_files(data_dir, partition, files)
    y = load_y_files(data_dir, partition)
    print(f"{partition}_files={files}", flush=True)
    print(f"X_{partition}={x.shape} Y_{partition}={y.shape}", flush=True)
    return x, y, files


def macro_f1_score(y_true, y_pred, num_classes):
    scores = []
    for cls in range(num_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        scores.append(f1)
    return float(np.mean(scores))


def conv_bn_relu(x, filters, kernel_size, index):
    x = Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same",
        use_bias=False,
        name=f"conv{index}",
    )(x)
    x = BatchNormalization(name=f"batchnorm{index}")(x)
    return Activation("relu", name=f"relu{index}")(x)


def build_model(input_shape, num_classes, variant):
    input_smartphone = Input(shape=input_shape, name="input_smartphone")

    if variant == "half_filters":
        filters = [16, 32, 64]
    elif variant == "deeper":
        filters = [32, 64, 128, 128, 128]
    else:
        filters = [32, 64, 128]

    kernel_sizes = [5] + [3] * (len(filters) - 1)
    x = input_smartphone
    for index, (filter_count, kernel_size) in enumerate(zip(filters, kernel_sizes), start=1):
        x = conv_bn_relu(x, filter_count, kernel_size, index)
        if index in (1, 2):
            x = MaxPool1D(pool_size=2, name=f"maxpool{index}")(x)

    if variant == "no_gap":
        x = Flatten(name="flatten")(x)
        x = Dense(128, activation="relu", name="dense_after_flatten")(x)
    else:
        x = GlobalAveragePooling1D(name="global_average_pooling")(x)

    if variant != "no_dropout":
        x = Dropout(rate=0.3, name="dropout")(x)

    x = Dense(num_classes, name="dense")(x)
    output = Activation("softmax", name="output")(x)
    return Model(inputs=input_smartphone, outputs=output, name=f"table11_{variant}")


def train_and_evaluate(variant_name, model, x_train, y_train, x_test, y_test_labels, args):
    checkpoint_dir = Path(args.out).resolve().parent / "table11_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{variant_name}.weights.h5"

    callbacks = [
        ReduceLROnPlateau(patience=5, min_lr=1e-5),
        EarlyStopping(patience=args.patience),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            save_best_only=True,
            save_weights_only=True,
        ),
    ]

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    started = time.time()
    history = model.fit(
        x_train,
        y_train,
        validation_split=args.validation_ratio,
        batch_size=args.batch_size,
        epochs=args.epochs,
        verbose=args.verbose,
        callbacks=callbacks,
    ).history

    if checkpoint_path.exists():
        model.load_weights(str(checkpoint_path))

    pred_prob = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    y_pred = np.argmax(pred_prob, axis=1)
    accuracy = float(np.mean(y_pred == y_test_labels))
    macro_f1 = macro_f1_score(y_test_labels, y_pred, len(CLASSES))

    val_loss_history = history.get("val_loss", [])
    best_epoch = int(np.argmin(val_loss_history) + 1) if val_loss_history else len(history.get("loss", []))
    result = {
        "accuracy_percent": round(accuracy * 100, 2),
        "macro_f1_percent": round(macro_f1 * 100, 2),
        "params": int(model.count_params()),
        "params_k": round(model.count_params() / 1000.0, 2),
        "best_epoch": best_epoch,
        "epochs_ran": len(history.get("loss", [])),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    print(f"RESULT {variant_name} {json.dumps(result, ensure_ascii=False)}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/UCI HAR Dataset")
    parser.add_argument("--out", default="outputs/ablation/uci_har_table11_results.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-ratio", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", type=int, default=2)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full", "no_dropout", "no_gap", "half_filters", "deeper"],
    )
    args = parser.parse_args()

    set_seed(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    x_train, y_train_raw, train_files = load_files(args.data_root, "train")
    x_test, y_test_raw, test_files = load_files(args.data_root, "test")
    y_train = to_categorical(y_train_raw - 1, num_classes=len(CLASSES))
    y_test_labels = (y_test_raw.flatten() - 1).astype(np.int64)

    results = {
        "meta": {
            "data_root": args.data_root,
            "train_files": train_files,
            "test_files": test_files,
            "input_shape": list(x_train.shape[1:]),
            "classes": CLASSES,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "validation_ratio": args.validation_ratio,
            "seed": args.seed,
            "source_model": "src/model.py",
        },
        "variants": {},
    }

    display_names = {
        "full": "Full Model",
        "no_dropout": "w/o Dropout",
        "no_gap": "w/o GAP (Flatten + Dense)",
        "half_filters": "Fewer Filters (half)",
        "deeper": "Deeper (5 Conv layers)",
    }

    for variant in args.variants:
        if variant not in display_names:
            raise ValueError(f"Unknown variant: {variant}")
        print(f"=== {display_names[variant]} / {variant} ===", flush=True)
        tf.keras.backend.clear_session()
        set_seed(args.seed)
        model = build_model(x_train.shape[1:], len(CLASSES), variant)
        results["variants"][display_names[variant]] = train_and_evaluate(
            variant,
            model,
            x_train,
            y_train,
            x_test,
            y_test_labels,
            args,
        )
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
