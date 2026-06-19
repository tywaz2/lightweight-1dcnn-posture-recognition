#!/usr/bin/env python3
"""Real-time Raspberry Pi inference for GY-601N1/BMI323 IMU streams."""

from __future__ import annotations

import argparse
import struct
import time
from collections import deque
from pathlib import Path

import numpy as np

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

try:
    from smbus2 import SMBus
except ImportError as exc:
    raise SystemExit("Install smbus2 on Raspberry Pi: pip install smbus2") from exc


CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="outputs/tflite/model_1dcnn_int8.tflite")
    parser.add_argument("--scaler", default=None, help="Optional .npz with mean/std arrays.")
    parser.add_argument("--bus", type=int, default=1)
    parser.add_argument("--address", type=lambda x: int(x, 0), default=0x52)
    parser.add_argument("--register", type=lambda x: int(x, 0), default=0x08)
    parser.add_argument("--sample-rate", type=float, default=50.0)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--print-every-window", action="store_true")
    return parser.parse_args()


def read_imu_sample(bus: SMBus, address: int, register: int) -> np.ndarray:
    """Read one [ax, ay, az, gx, gy, gz] sample from the sensor."""

    data = bus.read_i2c_block_data(address, register, 12)
    raw = struct.unpack("<hhhhhh", bytes(data))
    acc = [value / 16384.0 for value in raw[:3]]
    gyro = [value / 131.0 for value in raw[3:]]
    return np.asarray(acc + gyro, dtype=np.float32)


def load_scaler(path: str | None) -> tuple[np.ndarray, np.ndarray] | None:
    if not path:
        return None
    scaler = np.load(path)
    return scaler["mean"].astype(np.float32), scaler["std"].astype(np.float32)


def prepare_input(window: np.ndarray, scaler: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    x = window[None, ...].astype(np.float32)
    if scaler is not None:
        mean, std = scaler
        x = (x - mean) / std
    return x.astype(np.float32)


def invoke(interpreter: Interpreter, x: np.ndarray) -> tuple[int, float, np.ndarray]:
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    model_input = x
    if input_details["dtype"] == np.int8:
        scale, zero_point = input_details["quantization"]
        model_input = np.round(x / scale + zero_point).clip(-128, 127).astype(np.int8)
    elif input_details["dtype"] == np.uint8:
        scale, zero_point = input_details["quantization"]
        model_input = np.round(x / scale + zero_point).clip(0, 255).astype(np.uint8)

    start = time.perf_counter()
    interpreter.set_tensor(input_details["index"], model_input)
    interpreter.invoke()
    latency_ms = (time.perf_counter() - start) * 1000.0

    output = interpreter.get_tensor(output_details["index"])[0]
    if output_details["dtype"] in (np.int8, np.uint8):
        scale, zero_point = output_details["quantization"]
        output = (output.astype(np.float32) - zero_point) * scale

    pred = int(np.argmax(output))
    return pred, latency_ms, output


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    scaler = load_scaler(args.scaler)

    buffer: deque[np.ndarray] = deque(maxlen=args.window)
    sample_interval = 1.0 / args.sample_rate
    sample_count = 0

    print(f"Reading I2C address 0x{args.address:02x} on bus {args.bus}")
    print(f"Model: {model_path}")

    with SMBus(args.bus) as bus:
        while True:
            loop_start = time.perf_counter()
            buffer.append(read_imu_sample(bus, args.address, args.register))
            sample_count += 1

            if len(buffer) == args.window and sample_count % args.stride == 0:
                window = np.stack(buffer, axis=0)
                x = prepare_input(window, scaler)
                pred, latency_ms, scores = invoke(interpreter, x)
                label = CLASS_NAMES[pred] if pred < len(CLASS_NAMES) else str(pred)
                confidence = float(np.max(scores))
                print(f"{label:20s} confidence={confidence:.4f} latency_ms={latency_ms:.3f}")
                if args.print_every_window:
                    print(scores)

            elapsed = time.perf_counter() - loop_start
            time.sleep(max(0.0, sample_interval - elapsed))


if __name__ == "__main__":
    main()
