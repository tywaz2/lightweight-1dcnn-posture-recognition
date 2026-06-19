# Hardware Setup

## Components

| Component | Model/specification | Quantity | Approx. cost |
| --- | --- | ---: | ---: |
| Edge board | Raspberry Pi Zero 2 W | 1 | CNY 120 |
| IMU module | GY-601N1 with BMI323 6-axis IMU | 1 | CNY 40 |
| Power supply | 3.7 V Li-ion battery and 5 V boost converter | 1 | CNY 60 |
| Wiring/enclosure | Jumper wires and 3D printed case | 1 | CNY 20 |

Approximate total hardware cost: CNY 240.

![System architecture](assets/system_architecture.png)

## I2C wiring

| GY-601N1 pin | Raspberry Pi pin | Function |
| --- | --- | --- |
| VCC | 3.3 V, physical pin 1 | Power |
| GND | GND, physical pin 6 | Ground |
| RC | GPIO3/SCL, physical pin 5 | I2C clock |
| DT | GPIO2/SDA, physical pin 3 | I2C data |
| PS | GND | MCU_IIC mode selection |

The IMU I2C address is `0x52`.

## Sensor reading

The acquisition script reads 12 bytes from register `0x08`.

The byte block contains six signed 16-bit little-endian values:

```text
acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
```

Conversion:

```text
acceleration_g = raw_accel_value / 16384.0
angular_velocity_deg_s = raw_gyro_value / 131.0
```

## Raspberry Pi setup

Enable I2C:

```bash
sudo raspi-config
```

Then select:

```text
Interface Options -> I2C -> Enable
```

Install dependencies:

```bash
sudo apt-get update
sudo apt-get install -y python3-pip i2c-tools
pip install -r requirements-rpi.txt
```

Check the sensor:

```bash
i2cdetect -y 1
```

The expected address is `0x52`.

Run inference:

```bash
python src/raspberry_pi/realtime_inference.py \
  --model outputs/tflite/model_1dcnn_int8.tflite
```

## Prototype

![Hardware prototype](assets/hardware_prototype.png)
