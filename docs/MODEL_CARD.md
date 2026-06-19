# Model Card

## Model

Lightweight 1D-CNN for human posture/activity recognition from wearable IMU windows.

Input:

```text
shape: (128, 6)
channels: ax, ay, az, gx, gy, gz
```

Output classes:

```text
WALKING
WALKING_UPSTAIRS
WALKING_DOWNSTAIRS
SITTING
STANDING
LAYING
```

## Architecture

| Layer | Configuration | Output |
| --- | --- | --- |
| Input | 128 samples, 6 channels | `(128, 6)` |
| Conv1D + BN + ReLU | 32 filters, kernel 5, same padding | `(128, 32)` |
| MaxPool1D | pool size 2 | `(64, 32)` |
| Conv1D + BN + ReLU | 64 filters, kernel 3, same padding | `(64, 64)` |
| MaxPool1D | pool size 2 | `(32, 64)` |
| Conv1D + BN + ReLU | 128 filters, kernel 3, same padding | `(32, 128)` |
| GlobalAveragePooling1D | - | `(128)` |
| Dropout | rate 0.3 | `(128)` |
| Dense + Softmax | 6 classes | `(6)` |

Total parameters: 33.35K.

![Model architecture](assets/model_architecture.png)

## Training data

Public training uses UCI-HAR.

Optional local fine-tuning/evaluation can use user-provided IMU recordings, but raw and processed local data are not released.

## Intended use

- Research on lightweight wearable sensor HAR.
- Raspberry Pi Zero 2 W edge inference demonstrations.
- Reproduction of the training and deployment pipeline.

## Out-of-scope use

- Medical diagnosis.
- Safety-critical fall detection or emergency response without additional validation.
- Deployment to populations, sensor placements, or activities not represented in the training/evaluation data.

## Known limitations

- Performance depends on sensor placement, orientation, calibration, and sampling stability.
- The included local-data workflow scripts require users to provide their own consent-compatible data.

## Quantization

The workflow can generate:

- FP32 Keras model,
- FP32 TFLite model,
- INT8 TFLite model.

The INT8 model is intended for Raspberry Pi inference.
