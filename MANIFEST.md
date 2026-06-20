# Public Release Manifest

## Included

- Cleaned Python source code for UCI-HAR training, evaluation, quantization, Raspberry Pi inference, local IMU CSV processing, fine-tuning, and ablation workflow scripts.
- Archived copy of the original single-file UCI-HAR training script: `src/original_uci_har_training.py`.
- Model artifact instructions under `models/`, without committed model files.
- Non-result project figures under `docs/assets/`.
- Result generation scripts, without precomputed result files.
- Documentation for experiment workflow, hardware setup, data policy, and model card.

## Excluded

- Raw local/private participant CSV files.
- Processed private `.npy` arrays.
- Private dataset zip files.
- Model weight and TensorFlow Lite files.
- Precomputed experimental result tables.
- Confusion matrices, signal plots, training curves, and latency plots.
- Downloaded UCI-HAR archive and extracted directory.
- Local logs, training outputs, caches, and temporary files.

The `.gitignore` file is configured to exclude these private or generated files.
