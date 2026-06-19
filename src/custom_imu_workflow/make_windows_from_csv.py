#!/usr/bin/env python3
"""Convert local IMU CSV files into train/validation/test window arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


LABEL_MAP = {
    "WALKING": 0,
    "WALKING_UPSTAIRS": 1,
    "WALKING_DOWNSTAIRS": 2,
    "SITTING": 3,
    "STANDING": 4,
    "LAYING": 5,
}

REQUIRED_COLUMNS = ["timestamp", "participant", "session", "label", "ax", "ay", "az", "gx", "gy", "gz"]
CHANNEL_COLUMNS = ["ax", "ay", "az", "gx", "gy", "gz"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sample-rate", type=float, default=50.0)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--step", type=int, default=64)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def normalize_label(value: object) -> str:
    label = str(value).strip().upper()
    return label.replace("-", "_").replace(" ", "_")


def resample_frame(df: pd.DataFrame, sample_rate: float) -> np.ndarray:
    df = df.sort_values("timestamp").reset_index(drop=True)
    t = df["timestamp"].to_numpy(dtype=np.float64)
    t = t - t[0]
    duration = float(t[-1])
    if duration <= 0:
        raise ValueError("CSV duration must be positive")

    target_t = np.arange(0.0, duration, 1.0 / sample_rate)
    channels = []
    for col in CHANNEL_COLUMNS:
        channels.append(np.interp(target_t, t, df[col].to_numpy(dtype=np.float32)))
    return np.stack(channels, axis=1).astype(np.float32)


def build_windows(raw_dir: Path, sample_rate: float, window: int, step: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    x_list = []
    y_list = []
    meta_rows = []
    csv_files = sorted(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {missing}")

        label_name = normalize_label(df["label"].iloc[0])
        if label_name not in LABEL_MAP:
            raise ValueError(f"Unknown label {label_name!r} in {csv_path}")

        participant = str(df["participant"].iloc[0])
        session = str(df["session"].iloc[0])
        signal = resample_frame(df, sample_rate)

        if len(signal) < window:
            print(f"Skipping short recording: {csv_path} ({len(signal)} samples)")
            continue

        for start in range(0, len(signal) - window + 1, step):
            end = start + window
            x_list.append(signal[start:end])
            y_list.append(LABEL_MAP[label_name])
            meta_rows.append(
                {
                    "source_file": str(csv_path),
                    "participant": participant,
                    "session": session,
                    "label": label_name,
                    "start_sample": start,
                    "end_sample": end,
                }
            )

    if not x_list:
        raise RuntimeError("No windows were generated.")

    return np.stack(x_list).astype(np.float32), np.asarray(y_list, dtype=np.int64), pd.DataFrame(meta_rows)


def save_split(out_dir: Path, split: str, x: np.ndarray, y: np.ndarray, meta: pd.DataFrame) -> None:
    np.save(out_dir / f"X_{split}.npy", x)
    np.save(out_dir / f"y_{split}.npy", y)
    meta.to_csv(out_dir / f"meta_{split}.csv", index=False)


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x, y, meta = build_windows(raw_dir, args.sample_rate, args.window, args.step)
    indices = np.arange(len(y))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )
    relative_val_size = args.val_size / (1.0 - args.test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val_size,
        random_state=args.seed,
        stratify=y[train_val_idx],
    )

    save_split(out_dir, "train", x[train_idx], y[train_idx], meta.iloc[train_idx].reset_index(drop=True))
    save_split(out_dir, "val", x[val_idx], y[val_idx], meta.iloc[val_idx].reset_index(drop=True))
    save_split(out_dir, "test", x[test_idx], y[test_idx], meta.iloc[test_idx].reset_index(drop=True))

    summary = []
    for split, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        counts = pd.Series(y[idx]).value_counts().sort_index()
        for class_id, count in counts.items():
            label = next(name for name, value in LABEL_MAP.items() if value == class_id)
            summary.append({"split": split, "label": label, "windows": int(count)})
    pd.DataFrame(summary).to_csv(out_dir / "split_summary.csv", index=False)

    print(f"Wrote processed windows to {out_dir}")
    print(f"Total windows: {len(y)}")


if __name__ == "__main__":
    main()
