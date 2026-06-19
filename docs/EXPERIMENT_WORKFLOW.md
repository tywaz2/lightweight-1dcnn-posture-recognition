# Experimental Workflow

This document describes how to reproduce the public parts of the project workflow. It intentionally does not include precomputed experimental results or private recordings.

## 1. Public benchmark training on UCI-HAR

The proposed model uses six inertial channels:

```text
total_acc_x, total_acc_y, total_acc_z,
body_gyro_x, body_gyro_y, body_gyro_z
```

Each input window has shape `(128, 6)`, matching the 2.56 s UCI-HAR windows sampled at 50 Hz.

Run:

```bash
python src/train_uci_har.py --download --out-dir outputs/uci_training
```

Main local outputs:

```text
outputs/uci_training/
|-- training_history.csv
|-- uci_metrics.json
|-- uci_predictions.csv
|-- uci_confusion_matrix.csv
|-- weights_1dcnn.weights.h5
|-- model_1dcnn_fp32.h5
`-- uci_scaler.npz
```

Generated outputs under `outputs/` are ignored by Git.

## 2. TensorFlow Lite conversion

Convert the trained model:

```bash
python src/convert_tflite.py \
  --download \
  --model outputs/uci_training/model_1dcnn_fp32.h5 \
  --out-dir outputs/tflite
```

The conversion script writes local FP32 and INT8 TensorFlow Lite files under `outputs/tflite/`.

The INT8 conversion uses representative UCI-HAR windows for calibration.

## 3. Edge deployment

The deployment target is Raspberry Pi Zero 2 W with a GY-601N1/BMI323 IMU module connected through I2C.

Run on Raspberry Pi:

```bash
pip install -r requirements-rpi.txt
python src/raspberry_pi/realtime_inference.py \
  --model outputs/tflite/model_1dcnn_int8.tflite \
  --sample-rate 50
```

The script:

1. reads 12 bytes from register `0x08`,
2. converts accelerometer and gyroscope raw values,
3. keeps a sliding buffer of 128 samples,
4. optionally normalizes the window if a local scaler is supplied,
5. runs TFLite inference,
6. prints the predicted class and per-window timing locally.

## 4. Local IMU CSV workflow

To run the workflow with local IMU recordings, prepare CSV files with the following columns:

```text
timestamp, participant, session, label, ax, ay, az, gx, gy, gz
```

Class labels:

```text
WALKING
WALKING_UPSTAIRS
WALKING_DOWNSTAIRS
SITTING
STANDING
LAYING
```

Create processed windows locally:

```bash
python src/custom_imu_workflow/make_windows_from_csv.py \
  --raw-dir data/local_imu/raw \
  --out-dir data/local_imu/processed \
  --sample-rate 50 \
  --window 128 \
  --step 64
```

This creates local files:

```text
X_train.npy, y_train.npy, meta_train.csv
X_val.npy, y_val.npy, meta_val.csv
X_test.npy, y_test.npy, meta_test.csv
split_summary.csv
```

These files are ignored by Git and must not be committed.

Run direct inference locally:

```bash
python src/custom_imu_workflow/evaluate_custom_imu.py \
  --data-dir data/local_imu/processed \
  --model outputs/uci_training/model_1dcnn_fp32.h5 \
  --out-dir outputs/custom_imu_direct
```

Run fine-tuning locally:

```bash
python src/custom_imu_workflow/finetune_custom_imu.py \
  --data-dir data/local_imu/processed \
  --model outputs/uci_training/model_1dcnn_fp32.h5 \
  --out-dir outputs/custom_imu_finetune
```

Generated local metrics, predictions, and confusion matrices stay under `outputs/` and are ignored by Git.

## 5. Ablation study

Run the ablation script locally:

```bash
python src/benchmarks/run_ablation_uci_har.py \
  --data-root "data/UCI HAR Dataset" \
  --out outputs/ablation/uci_har_table11_results.json
```

## 6. Baseline comparison

The baseline script in `src/benchmarks/benchmark_table7.py` reproduces the PyTorch-side comparison workflow used for SVM, LSTM, DeepConvLSTM, and TinyHAR.

DeepConvLSTM and TinyHAR require their original external model source directories. If those external repositories are not available, run only the built-in baselines:

```bash
python src/benchmarks/benchmark_table7.py \
  --data-root "data/UCI HAR Dataset" \
  --models svm lstm \
  --out outputs/table7_builtin_baselines.json
```

## 7. Release policy

Before making the repository public:

- confirm the repository name,
- keep raw recordings, processed arrays, generated metrics, confusion matrices, and result figures out of Git.
