from __future__ import annotations

from pathlib import Path
from typing import Optional

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    InputLayer,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

from config import (
    AUGMENTATION_PARAMS,
    BATCH_SIZE,
    EARLY_STOPPING_MONITOR,
    EARLY_STOPPING_PATIENCE,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    LEARNING_RATE,
    LOSS_FUNCTION,
    METRICS,
    MODEL_INPUT_SHAPE,
    MODEL_PATH,
    NUM_EPOCHS,
    NUM_EMOTIONS,
    SAVE_MODELS,
    USE_DATA_AUGMENTATION,
    VALIDATION_SPLIT,
)


def build_cnn_model(
    input_shape: tuple = MODEL_INPUT_SHAPE,
    num_classes: int = NUM_EMOTIONS,
) -> Sequential:
    """Build a convolutional neural network for emotion classification."""
    model = Sequential(
        [
            InputLayer(input_shape=input_shape),
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            Conv2D(128, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            Conv2D(256, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            Flatten(),
            Dense(512, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ]
    )

    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss=LOSS_FUNCTION, metrics=METRICS)

    return model


def build_training_generator(X_train, y_train):
    """Build a training generator when augmentation is enabled."""
    if USE_DATA_AUGMENTATION:
        datagen = ImageDataGenerator(**AUGMENTATION_PARAMS)
        return datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)

    return None


def train_model(
    model,
    X_train,
    y_train,
    epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    validation_split: float = VALIDATION_SPLIT,
    model_path: Optional[Path] = None,
):
    """Train the CNN model and save the best checkpoint."""
    checkpoint_path = Path(model_path or MODEL_PATH)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        EarlyStopping(
            monitor=EARLY_STOPPING_MONITOR,
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    training_generator = build_training_generator(X_train, y_train)
    if training_generator is not None:
        history = model.fit(
            training_generator,
            epochs=epochs,
            callbacks=callbacks,
            verbose=2,
        )
    else:
        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=2,
        )

    if SAVE_MODELS:
        model.save(str(checkpoint_path))

    return history


def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model on test data."""
    return model.evaluate(X_test, y_test, verbose=2)
