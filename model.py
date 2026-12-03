
import tensorflow as tf

from tensorflow.keras import layers, models


def build_cnn_model(num_classes=7):

    model = models.Sequential([

        # Giriş katmanı
        layers.Input(shape=(48, 48, 1)),

        # 1. CNN bloğu
        layers.Conv2D(
            32, (3, 3), padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.Activation("relu"),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # 2. CNN bloğu
        layers.Conv2D(
            64, (3, 3), padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.Activation("relu"),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # 3. CNN bloğu
        layers.Conv2D(
            128, (3, 3), padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.Activation("relu"),

        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Sınıflandırma katmanları
        layers.Flatten(),

        layers.Dense(128, activation="relu"),

        layers.BatchNormalization(),

        layers.Dropout(0.5),

        # Çıkış katmanı
        layers.Dense(num_classes, activation="softmax")

    ])

    return model
