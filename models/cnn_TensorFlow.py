"""
models/cnn.py  —  TensorFlow version
──────────────────────────────────────
CNN Architecture for Intel Image Classification.

Input  : (150, 150, 3)  images normalisées [0, 1]
Output : 6 classes softmax

Architecture
────────────
Block 1 : Conv(32)  → BN → ReLU → Conv(32)  → BN → ReLU → MaxPool(2) → SpatialDropout
Block 2 : Conv(64)  → BN → ReLU → Conv(64)  → BN → ReLU → MaxPool(2) → SpatialDropout
Block 3 : Conv(128) → BN → ReLU → Conv(128) → BN → ReLU → MaxPool(2) → SpatialDropout
Block 4 : Conv(256) → BN → ReLU → Conv(256) → BN → ReLU → MaxPool(2) → SpatialDropout
Head    : Flatten → Dense(512) → ReLU → Dropout → Dense(128) → ReLU → Dense(6, softmax)

Réduction spatiale après 4 × MaxPool(2,2) : 150 → 75 → 37 → 18 → 9
"""

from tensorflow import keras
from tensorflow.keras import layers


def _conv_block(x, filters: int, dropout: float):
    """
    Double convolution block :
    Conv → BN → ReLU → Conv → BN → ReLU → MaxPool → SpatialDropout2D
    """
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.SpatialDropout2D(dropout / 2)(x)   # dropout sur feature maps entières
    return x


def build_intel_cnn(num_classes: int = 6, dropout: float = 0.4) -> keras.Model:
    """
    Construit et retourne le modèle IntelCNN.

    Parameters
    ──────────
    num_classes : nombre de classes de sortie (default 6)
    dropout     : taux de dropout global (default 0.4)

    Returns
    ───────
    keras.Model compilable
    """
    inputs = keras.Input(shape=(150, 150, 3), name="input")

    x = _conv_block(inputs, 32,  dropout)   # → (75,  75,  32)
    x = _conv_block(x,      64,  dropout)   # → (37,  37,  64)
    x = _conv_block(x,      128, dropout)   # → (18,  18, 128)
    x = _conv_block(x,      256, dropout)   # → (9,    9, 256)

    x = layers.Flatten()(x)
    x = layers.Dense(512, name="fc1")(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, name="fc2")(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(dropout / 2)(x)
    x = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs, x, name="KhadidiatouBOP_model")
    return model


# ── Sanity check ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np
    model = build_intel_cnn(num_classes=6)
    model.summary()
    dummy = np.zeros((4, 150, 150, 3), dtype="float32")
    out   = model(dummy)
    print(f"\nOutput shape : {out.shape}")   # (4, 6)