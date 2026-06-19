"""Archived copy of the original single-file UCI-HAR training script.

For the cleaned and documented entry points, use:

- src/train_uci_har.py
- src/evaluate_uci_har.py
- src/convert_tflite.py

This file is kept to make the code release traceable to the original
original experiment script.
"""

import matplotlib
import matplotlib.pyplot as plt
import os
import zipfile
import urllib.request
import pandas as pd
import numpy as np
from keras.layers import *
from keras.callbacks import *
from keras.models import Model
from keras.utils import to_categorical
from numpy import mean
from numpy import std
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import Flatten
from keras.layers import Dropout
from keras.layers import LSTM
from keras.utils import to_categorical
from matplotlib import pyplot
url_dataset = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip'
file_name = 'UCI HAR Dataset.zip'
data_dir = 'UCI HAR Dataset'
classes = [
    "WALKING", 
    "WALKING_UPSTAIRS", 
    "WALKING_DOWNSTAIRS", 
    "SITTING", 
    "STANDING", 
    "LAYING"
]
nb_classes = len(classes)
validation_ratio = 0.2
if (not os.path.exists(file_name)):
    # Download
    print('Download in progress...')
    urllib.request.urlretrieve(url_dataset, file_name)
    print('Finished downloading')
    # Extract
    with zipfile.ZipFile(file_name,"r") as zip_ref:
        zip_ref.extractall()
    print('Finished extracting zip')
else:
    print('Zip file exists')
print("Using local dataset dir:", data_dir)
def grab_filenames(partition):
    signal_names = [
        'total_acc_x',
        'total_acc_y',
        'total_acc_z',
        'body_gyro_x',
        'body_gyro_y',
        'body_gyro_z'
    ]

    files = [f'{name}_{partition}.txt' for name in signal_names]
    return files
def load_X_files(partition, files):
    data = []
    for file in files:
        txt = pd.read_csv(os.path.join(data_dir,partition,'Inertial Signals',file),header=None,sep=r'\s+',dtype=np.float64)
        data.append(txt.values)
    data = np.dstack(data) 
    return data
def load_Y_files(partition):
    data = pd.read_csv(os.path.join(data_dir,partition,'y_'+partition+'.txt'),header=None)
    return data.values
def load_files(partition):
    files = grab_filenames(partition)
    X = load_X_files(partition, files)
    Y = load_Y_files(partition)
    print('Reading X_{} with shape: {}'.format(partition,X.shape))
    print('Reading Y_{} with shape: {}'.format(partition,Y.shape))
    return X,Y
X_train, Y_train = load_files('train')
X_test, Y_test_cat = load_files('test')
Y_train = to_categorical(Y_train-1) 
Y_test = to_categorical(Y_test_cat-1)
Y_test_cat = [item[0] for item in Y_test_cat]
# def custom_1d_cnn(conv_units):
#     input_smartphone = Input(shape=(X_train.shape[1], X_train.shape[2] ), name='input_smartphone')    
#     x = Conv1D(conv_units, kernel_size=3, activation='relu')(input_smartphone)
#     x = Conv1D(conv_units, kernel_size=3, activation='relu')(x)
#     x = MaxPool1D(pool_size=2)(x)
#     x = Conv1D(conv_units, kernel_size=3, activation='relu')(x)

#     # x = Conv1D(conv_units, kernel_size=3, activation='relu')(x)
#     # x = Conv1D(conv_units, kernel_size=3, activation='relu')(x)
#     # x = Flatten()(x)
#     # x = Dense(128, activation='relu')(x)

#     x = GlobalAveragePooling1D()(x)
#     x = Dropout(0.5)(x)
#     output = Dense(nb_classes, activation='softmax', name='output')(x)
#     model = Model(inputs=input_smartphone,outputs=output) 
#     return model
def custom_1d_cnn():
    input_smartphone = Input(
        shape=(X_train.shape[1], X_train.shape[2]),
        name='input_smartphone'
    )
    # Conv1: (128, 6) -> (128, 32)
    x = Conv1D(
        filters=32,
        kernel_size=5,
        padding='same',
        use_bias=False,
        name='conv1'
    )(input_smartphone)
    x = BatchNormalization(name='batchnorm1')(x)
    x = Activation('relu', name='relu1')(x)

    # MaxPool1: (128, 32) -> (64, 32)
    x = MaxPool1D(
        pool_size=2,
        name='maxpool1'
    )(x)

    # Conv2: (64, 32) -> (64, 64)
    x = Conv1D(
        filters=64,
        kernel_size=3,
        padding='same',
        use_bias=False,
        name='conv2'
    )(x)
    x = BatchNormalization(name='batchnorm2')(x)
    x = Activation('relu', name='relu2')(x)

    # MaxPool2: (64, 64) -> (32, 64)
    x = MaxPool1D(
        pool_size=2,
        name='maxpool2'
    )(x)

    # Conv3: (32, 64) -> (32, 128)
    x = Conv1D(
        filters=128,
        kernel_size=3,
        padding='same',
        use_bias=False,
        name='conv3'
    )(x)
    x = BatchNormalization(name='batchnorm3')(x)
    x = Activation('relu', name='relu3')(x)

    # GlobalAveragePooling: (32, 128) -> (128)
    x = GlobalAveragePooling1D(
        name='global_average_pooling'
    )(x)

    # Dropout: rate=0.3
    x = Dropout(
        rate=0.3,
        name='dropout'
    )(x)

    # Dense: (128) -> nb_classes
    x = Dense(
        nb_classes,
        name='dense'
    )(x)

    # Softmax: (nb_classes) -> nb_classes
    output = Activation(
        'softmax',
        name='output'
    )(x)

    model = Model(
        inputs=input_smartphone,
        outputs=output
    )
    return model
# callbacks
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=1e-5,
    verbose=1
)

stop_early = EarlyStopping(
    monitor="val_loss",
    patience=20,
    restore_best_weights=True,
    verbose=1
)

model_ckpt = ModelCheckpoint(
    filepath="weights_1dcnn.hdf5",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)
# reduce_lr = ReduceLROnPlateau(patience=5, min_lr=0.00001)
# stop_early = EarlyStopping(patience=30)
# model_ckpt = ModelCheckpoint(filepath='weights_1dcnn.hdf5', save_best_only=True)
callbacks = [reduce_lr, stop_early, model_ckpt]
model = custom_1d_cnn()
def train_model(model, X, Y, batch_size=64, epochs=100, callbacks=callbacks):
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    results = model.fit(X,Y,
                        validation_split = validation_ratio,
                        batch_size = batch_size,
                        epochs = epochs,
                        verbose = 1,
                        callbacks = callbacks)
    results = results.history
    return results
results = train_model(model,X_train,Y_train,batch_size=32,callbacks=callbacks)
#load best model
model = custom_1d_cnn()
# model = custom_1d_cnn(conv_units=64)
model.load_weights('weights_1dcnn.hdf5')
model.summary()
print(grab_filenames("train"))
