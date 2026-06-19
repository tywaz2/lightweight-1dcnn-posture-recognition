# Data Availability

## Public data

The UCI-HAR dataset is public and can be downloaded from the UCI Machine Learning Repository:

```text
https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip
```

The scripts can download and extract it automatically:

```bash
python src/train_uci_har.py --download
```

## Local/private recordings

Local/private IMU recordings are not included in this repository.

Reason:

- they can contain participant-specific wearable sensor recordings,
- release may require explicit participant/data-sharing consent,
- the repository can still provide reproducible code and a complete workflow without exposing raw recordings.

The repository includes scripts that allow readers to reproduce the same workflow using their own local data.

## Required local CSV schema

Local IMU CSV files should contain:

```text
timestamp, participant, session, label, ax, ay, az, gx, gy, gz
```

Notes:

- `timestamp` is in seconds or another monotonic unit convertible to seconds.
- `participant` is an anonymized identifier such as `P01`.
- `session` is an experiment/session identifier.
- `label` is one of the six UCI-HAR labels.
- `ax`, `ay`, `az` are acceleration channels.
- `gx`, `gy`, `gz` are gyroscope channels.

## Processed local arrays

The processing script creates:

```text
X_train.npy, y_train.npy, meta_train.csv
X_val.npy, y_val.npy, meta_val.csv
X_test.npy, y_test.npy, meta_test.csv
split_summary.csv
```

These files are ignored by Git and must not be committed.

## Results and derived outputs

The repository does not include result tables, confusion matrices, signal plots, or aggregate summaries.

If you generate these files locally, keep them under `outputs/` or another ignored local directory and do not commit them.
