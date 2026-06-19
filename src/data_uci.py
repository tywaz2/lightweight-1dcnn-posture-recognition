"""Utilities for downloading and loading the UCI-HAR inertial signals."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
UCI_ZIP_NAME = "UCI HAR Dataset.zip"
UCI_DIR_NAME = "UCI HAR Dataset"

SIGNAL_NAMES = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]


def download_uci_har(parent_dir: str | Path = "data") -> Path:
    """Download and extract UCI-HAR if it is not already present."""

    parent = Path(parent_dir)
    parent.mkdir(parents=True, exist_ok=True)
    dataset_dir = parent / UCI_DIR_NAME
    zip_path = parent / UCI_ZIP_NAME

    if dataset_dir.exists():
        return dataset_dir

    if not zip_path.exists():
        print(f"Downloading UCI-HAR to {zip_path} ...", flush=True)
        urllib.request.urlretrieve(UCI_URL, zip_path)

    print(f"Extracting {zip_path} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(parent)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Expected extracted dataset at {dataset_dir}")
    return dataset_dir


def _load_x_files(data_dir: Path, partition: str) -> np.ndarray:
    signal_dir = data_dir / partition / "Inertial Signals"
    suffix = "train" if partition == "train" else "test"
    arrays = []
    missing = []

    for name in SIGNAL_NAMES:
        path = signal_dir / f"{name}_{suffix}.txt"
        if not path.exists():
            missing.append(str(path))
            continue
        arrays.append(pd.read_csv(path, header=None, sep=r"\s+", dtype=np.float32).values)

    if missing:
        raise FileNotFoundError("Missing UCI-HAR signal files:\n" + "\n".join(missing))

    return np.dstack(arrays).astype(np.float32)


def _load_y_file(data_dir: Path, partition: str) -> np.ndarray:
    suffix = "train" if partition == "train" else "test"
    path = data_dir / partition / f"y_{suffix}.txt"
    y = pd.read_csv(path, header=None).values.reshape(-1).astype(np.int64)
    return y - 1


def load_uci_har(
    data_dir: str | Path = "data/UCI HAR Dataset",
    download: bool = False,
    standardize: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray] | None]:
    """Load train/test splits.

    Labels are returned as zero-based integer class IDs. If ``standardize`` is
    true, the train split channel mean/std is applied to both train and test.
    """

    data_path = Path(data_dir)
    if download:
        data_path = download_uci_har(data_path.parent)

    if not data_path.exists():
        raise FileNotFoundError(
            f"UCI-HAR dataset not found at {data_path}. "
            "Pass --download or set --data-dir to an existing extracted dataset."
        )

    x_train = _load_x_files(data_path, "train")
    y_train = _load_y_file(data_path, "train")
    x_test = _load_x_files(data_path, "test")
    y_test = _load_y_file(data_path, "test")

    scaler = None
    if standardize:
        mean = x_train.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        std = x_train.std(axis=(0, 1), keepdims=True).astype(np.float32)
        std[std < 1e-6] = 1.0
        x_train = ((x_train - mean) / std).astype(np.float32)
        x_test = ((x_test - mean) / std).astype(np.float32)
        scaler = {"mean": mean, "std": std}

    return x_train, y_train, x_test, y_test, scaler
