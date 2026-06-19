# Data directory

This repository does not include local/private IMU recordings.

The scripts use this directory for local datasets only:

- `data/UCI HAR Dataset/` can be downloaded automatically by `src/train_uci_har.py`.
- `data/local_imu/` may be created locally by users who have their own raw CSV recordings.

Do not commit private raw CSV files, processed `.npy` arrays, participant metadata, or downloaded UCI-HAR archives.
