"""Lightweight 1D-CNN model definition for 6-channel IMU windows."""

from __future__ import annotations

import tensorflow as tf


CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]


def build_model(input_shape: tuple[int, int] = (128, 6), num_classes: int = 6) -> tf.keras.Model:
    """Build the proposed lightweight 1D-CNN.

    The layer names intentionally match the released Keras artifact generated
    during the original experiments.
    """

    inputs = tf.keras.Input(shape=input_shape, name="input_smartphone")

    x = tf.keras.layers.Conv1D(
        32,
        5,
        padding="same",
        use_bias=False,
        name="conv1d",
    )(inputs)
    x = tf.keras.layers.BatchNormalization(name="batch_normalization")(x)
    x = tf.keras.layers.Activation("relu", name="activation")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="max_pooling1d")(x)

    x = tf.keras.layers.Conv1D(
        64,
        3,
        padding="same",
        use_bias=False,
        name="conv1d_1",
    )(x)
    x = tf.keras.layers.BatchNormalization(name="batch_normalization_1")(x)
    x = tf.keras.layers.Activation("relu", name="activation_1")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="max_pooling1d_1")(x)

    x = tf.keras.layers.Conv1D(
        128,
        3,
        padding="same",
        use_bias=False,
        name="conv1d_2",
    )(x)
    x = tf.keras.layers.BatchNormalization(name="batch_normalization_2")(x)
    x = tf.keras.layers.Activation("relu", name="activation_2")(x)

    x = tf.keras.layers.GlobalAveragePooling1D(name="global_average_pooling1d")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="dense")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="lightweight_1dcnn")
