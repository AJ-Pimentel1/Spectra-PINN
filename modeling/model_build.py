"""Builds the three CNNs and saves them, randomly initialized and compiled, for train.py.

    material_cnn   Pu vs U
    phase_cnn      pre vs post burst
    shared_cnn     one encoder with both heads, loss = BCE(material) + BCE(phase)

All three share the same encoder:

    spectrum (1024, 1) -> scalar normalization (fit to the training set in train.py)
    -> 4 x [Conv1D(k=7) -> BatchNorm -> ReLU], channels 16/32/64/128,
       max-pool x2 after the first three blocks
       (the last conv block, "last_conv", has 128 positions of ~22 keV each; Grad-CAM reads it)
    -> global average pool -> concat detector one-hot (NaI, CZT, HPGe)
    -> Dense(64, ReLU) -> Dropout(0.3) -> sigmoid head(s)

Heads are single sigmoid units: material predicts P(U), phase predicts P(post).

Output: modeling/checkpoints/{material,phase,shared}_cnn_init.keras

Usage:
    python model_build.py
"""

from pathlib import Path

import keras
from keras import layers

SEED = 42
N_ENERGY_BINS = 1024
N_DETECTORS = 3
CONV_CHANNELS = [16, 32, 64, 128]
KERNEL_SIZE = 7
N_POOLED_BLOCKS = 3  # pool after the first three conv blocks only
DENSE_UNITS = 64
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

TASKS = {
    "material": ["material"],
    "phase": ["phase"],
    "shared": ["material", "phase"],
}

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"


def init_path(model_name):
    return CHECKPOINT_DIR / f"{model_name}_cnn_init.keras"


@keras.saving.register_keras_serializable(package="spectra")
class FixedInputMask(layers.Layer):
    """Keeps the input where mask is 1 and replaces it with fill (the log of an empty bin) elsewhere."""

    def __init__(self, mask, fill, **kwargs):
        super().__init__(**kwargs)
        self.mask = [float(v) for v in mask]
        self.fill = float(fill)

    def call(self, x):
        mask = keras.ops.reshape(keras.ops.convert_to_tensor(self.mask, dtype=x.dtype), (1, -1, 1))
        return x * mask + self.fill * (1.0 - mask)

    def get_config(self):
        return {**super().get_config(), "mask": self.mask, "fill": self.fill}


def build_model(model_name, with_detector=True, input_mask=None, mask_fill=None):
    """Functional CNN with one sigmoid output per head in TASKS[model_name].

    with_detector=False drops the detector one-hot input, for models trained on a single
    detector (train_single.py); the model then takes only {"spectrum": ...}.
    input_mask (length N_ENERGY_BINS, 0/1) hides the input outside the mask, replacing it with
    mask_fill (train_attribution.py --hard-mask); the mask is part of the saved model.
    """
    spectrum = keras.Input(shape=(N_ENERGY_BINS, 1), name="spectrum")
    inputs = {"spectrum": spectrum}

    x = spectrum
    if input_mask is not None:
        x = FixedInputMask(input_mask, mask_fill, name="input_mask")(x)
    x = layers.Normalization(axis=None, name="normalization")(x)
    for i, channels in enumerate(CONV_CHANNELS):
        is_last = i == len(CONV_CHANNELS) - 1
        x = layers.Conv1D(channels, KERNEL_SIZE, padding="same", use_bias=False, name=f"conv{i + 1}")(x)
        x = layers.BatchNormalization(name=f"bn{i + 1}")(x)
        x = layers.ReLU(name="last_conv" if is_last else f"relu{i + 1}")(x)
        if i < N_POOLED_BLOCKS:
            x = layers.MaxPooling1D(2, name=f"pool{i + 1}")(x)

    x = layers.GlobalAveragePooling1D(name="gap")(x)
    if with_detector:
        inputs["detector"] = keras.Input(shape=(N_DETECTORS,), name="detector")
        x = layers.Concatenate(name="with_detector")([x, inputs["detector"]])
    x = layers.Dense(DENSE_UNITS, activation="relu", name="dense")(x)
    x = layers.Dropout(DROPOUT, name="dropout")(x)

    heads = TASKS[model_name]
    outputs = {head: layers.Dense(1, activation="sigmoid", name=head)(x) for head in heads}
    model = keras.Model(inputs=inputs, outputs=outputs,
                        name=f"{model_name}_cnn")

    model.compile(
        optimizer=keras.optimizers.Nadam(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY),
        loss={head: "binary_crossentropy" for head in heads},
        loss_weights={head: 1.0 for head in heads},
        metrics={head: [keras.metrics.BinaryAccuracy(name="accuracy"),
                        keras.metrics.F1Score(average="micro", threshold=0.5, name="f1"),
                        keras.metrics.AUC(name="auc")]
                 for head in heads},
    )
    return model


def main():
    keras.utils.set_random_seed(SEED)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    for model_name in TASKS:
        model = build_model(model_name)
        model.save(init_path(model_name))
        print(f"saved {init_path(model_name)} ({model.count_params():,} parameters)")


if __name__ == "__main__":
    main()
