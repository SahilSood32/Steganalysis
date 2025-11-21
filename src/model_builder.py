# src/model_builder.py

import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from keras.saving import register_keras_serializable


@register_keras_serializable(package="Custom", name="TLU")
class TLU(layers.Layer):
    def __init__(self, threshold=3.0, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def call(self, x):
        return K.clip(x, -self.threshold, self.threshold)

    def get_config(self):
        config = super().get_config()
        config.update({"threshold": self.threshold})
        return config


def residual_block(x, filters, pool=False):
    res = x

    x = layers.Conv2D(filters, 3, padding="same",
                      kernel_initializer="glorot_uniform")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(filters, 3, padding="same",
                      kernel_initializer="glorot_uniform")(x)
    x = layers.BatchNormalization()(x)

    # match skip connection channels
    if res.shape[-1] != filters:
        res = layers.Conv2D(filters, 1, padding="same",
                            kernel_initializer="glorot_uniform")(res)
        res = layers.BatchNormalization()(res)

    x = layers.Add()([x, res])
    x = layers.ReLU()(x)

    if pool:
        x = layers.MaxPooling2D()(x)

    return x


def build_srnet(input_size=(512, 512), num_maps=7, tlu_threshold=3.0):
    """
    A stronger SRNet-ish architecture suitable for residual maps.
    Optimized for CPU training with good capacity.
    """

    inp = layers.Input((input_size[0], input_size[1], num_maps))

    x = layers.Conv2D(16, 3, padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = TLU(tlu_threshold)(x)

    # Residual stages
    x = residual_block(x, 32)
    x = residual_block(x, 32, pool=True)

    x = residual_block(x, 64)
    x = residual_block(x, 64, pool=True)

    x = residual_block(x, 128)
    x = residual_block(x, 128, pool=True)

    # Classifier head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inp, out)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model
