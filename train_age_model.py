"""
Age estimation from face photos.

Trains a ResNet50 regression model on the ChaLearn Looking at People faces
dataset and prints MAE per epoch. Run this on a GPU machine: 7,591 images
through ResNet50 for 20 epochs is not a CPU job.

    python train_age_model.py

Set FACES_PATH to the folder that holds labels.csv and final_files/
(default: data/faces/).
"""

import os

import pandas as pd
from tensorflow.keras.applications.resnet import ResNet50
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def load_train(path):
    """Yield augmented training batches from the 75 percent split."""

    labels = pd.read_csv(path + 'labels.csv')

    train_datagen = ImageDataGenerator(
        rescale=1/255.,
        horizontal_flip=True,
        validation_split=0.25,
    )

    train_gen_flow = train_datagen.flow_from_dataframe(
        dataframe=labels,
        directory=path + 'final_files/',
        x_col='file_name',
        y_col='real_age',
        target_size=(224, 224),
        batch_size=32,
        class_mode='raw',
        subset='training',
        seed=12345,
    )

    return train_gen_flow


def load_test(path):
    """Yield unaugmented validation batches from the matching 25 percent split."""

    labels = pd.read_csv(path + 'labels.csv')

    test_datagen = ImageDataGenerator(
        rescale=1/255.,
        validation_split=0.25,
    )

    test_gen_flow = test_datagen.flow_from_dataframe(
        dataframe=labels,
        directory=path + 'final_files/',
        x_col='file_name',
        y_col='real_age',
        target_size=(224, 224),
        batch_size=32,
        class_mode='raw',
        subset='validation',
        seed=12345,
    )

    return test_gen_flow


def create_model(input_shape, weights='imagenet'):
    """Build ResNet50 with a single regression output. Pass weights=None to skip the download."""

    backbone = ResNet50(
        input_shape=input_shape,
        weights=weights,
        include_top=False,
    )

    model = Sequential()
    model.add(backbone)
    model.add(GlobalAveragePooling2D())
    model.add(Dense(1, activation='relu'))

    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss='mse',
        metrics=['mae'],
    )

    return model


def train_model(model, train_data, test_data, batch_size=None, epochs=20,
                steps_per_epoch=None, validation_steps=None):

    """Fit the model and return it."""

    if steps_per_epoch is None:
        steps_per_epoch = len(train_data)

    if validation_steps is None:
        validation_steps = len(test_data)

    # Stop once validation error stops improving and keep the best epoch,
    # so the saved model is the best one rather than the last one.
    early_stop = EarlyStopping(
        monitor='val_mae', mode='min', patience=3, restore_best_weights=True
    )

    model.fit(
        train_data,
        validation_data=test_data,
        batch_size=batch_size,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=[early_stop],
        verbose=2,
    )

    return model


if __name__ == '__main__':

    PATH = os.environ.get('FACES_PATH', 'data/faces/')

    train_data = load_train(PATH)
    test_data = load_test(PATH)

    model = create_model(input_shape=(224, 224, 3))
    model.summary()

    model = train_model(model, train_data, test_data)

    os.makedirs('models', exist_ok=True)
    model.save('models/age_resnet50.keras')
    print('saved models/age_resnet50.keras')
