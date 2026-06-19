# Lightweight 1D-CNN for Real-Time Human Posture Recognition on Raspberry Pi

This repository contains code and reproducible experimental workflow files for a lightweight IMU-based human posture recognition system. Model artifacts are generated locally and are not committed.

The project trains a compact 1D-CNN on the public UCI-HAR benchmark, exports TensorFlow Lite models for edge deployment, and documents Raspberry Pi Zero 2 W real-time inference with a low-cost GY-601N1/BMI323 6-axis IMU.

![Hardware prototype](docs/assets/hardware_prototype.png)

## Highlights

- Lightweight 1D-CNN for 6-channel IMU windows with shape `(128, 6)`.
- UCI-HAR public benchmark training and evaluation scripts.
- TensorFlow Lite FP32 and INT8 model export workflow.
- Raspberry Pi Zero 2 W real-time inference script for I2C IMU streaming.
- Local IMU CSV workflow scripts without releasing local/private recordings or precomputed metrics.
- Reproducibility documentation for training, quantization, deployment, and local evaluation workflow.

## Repository layout

```text
.
|-- src/
|   |-- data_uci.py
|   |-- model.py
|   |-- train_uci_har.py
|   |-- evaluate_uci_har.py
|   |-- convert_tflite.py
|   |-- original_uci_har_training.py
|   |-- raspberry_pi/
|   |   `-- realtime_inference.py
|   |-- custom_imu_workflow/
|   |   |-- make_windows_from_csv.py
|   |   |-- evaluate_custom_imu.py
|   |   `-- finetune_custom_imu.py
|   `-- benchmarks/
|       |-- run_ablation_uci_har.py
|       `-- benchmark_table7.py
|-- models/
|   `-- README.md
|-- docs/
|   |-- EXPERIMENT_WORKFLOW.md
|   |-- HARDWARE.md
|   |-- DATA.md
|   |-- MODEL_CARD.md
|   `-- assets/
|       |-- hardware_prototype.png
|       |-- system_architecture.png
|       `-- model_architecture.png
|-- results/
|   `-- README.md
`-- data/
    `-- README.md
```

## Image files

All image assets are stored in:

```text
docs/assets/
```

The repository only keeps non-result visual assets:

- `docs/assets/hardware_prototype.png`
- `docs/assets/system_architecture.png`
- `docs/assets/model_architecture.png`

Data-derived plots and result figures are not included.

## Data policy

The UCI-HAR dataset is public and is downloaded automatically by the training script when needed.

Local/private IMU recordings are **not included** in this repository. The repository only provides:

- processing and evaluation scripts,
- the required CSV format,
- commands for generating local outputs.

No raw private recordings, processed private arrays, summary tables, confusion matrices, or result figures are included.

See [docs/DATA.md](docs/DATA.md) for details.

## Quick start

Create an environment and install the training dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Train and evaluate the proposed model on UCI-HAR:

```bash
python src/train_uci_har.py --download --out-dir outputs/uci_training
```

Evaluate a locally trained Keras model or weights file:

```bash
python src/evaluate_uci_har.py --download --model outputs/uci_training/model_1dcnn_fp32.h5
python src/evaluate_uci_har.py --download --weights outputs/uci_training/weights_1dcnn.weights.h5
```

Convert a trained model to TensorFlow Lite:

```bash
python src/convert_tflite.py \
  --download \
  --model outputs/uci_training/model_1dcnn_fp32.h5 \
  --out-dir outputs/tflite
```

## Raspberry Pi deployment

Install Raspberry Pi runtime dependencies:

```bash
pip install -r requirements-rpi.txt
```

Run real-time inference with the INT8 model:

```bash
python src/raspberry_pi/realtime_inference.py \
  --model outputs/tflite/model_1dcnn_int8.tflite \
  --sample-rate 50
```

Hardware wiring and register details are documented in [docs/HARDWARE.md](docs/HARDWARE.md).

![Model architecture](docs/assets/model_architecture.png)

## Reproducing the workflow

The complete workflow is described in [docs/EXPERIMENT_WORKFLOW.md](docs/EXPERIMENT_WORKFLOW.md):

1. Train the lightweight 1D-CNN on UCI-HAR.
2. Export FP32 and INT8 TensorFlow Lite models.
3. Deploy the INT8 model to Raspberry Pi Zero 2 W.
4. Acquire IMU streams from the GY-601N1/BMI323 module.
5. Process local IMU CSV files into 128-sample windows locally.
6. Run direct inference, fine-tuning, ablation, and output generation locally.

## Citation

For now, cite this repository as software:

```bibtex
@software{lightweight_1dcnn_posture_2026,
  title = {Lightweight 1D-CNN for Real-Time Human Posture Recognition on Raspberry Pi with Low-Cost IMU Sensor},
  author = {Zhou Wu},
  year = {2026}
}
```

## License

This code is released under the MIT License.
