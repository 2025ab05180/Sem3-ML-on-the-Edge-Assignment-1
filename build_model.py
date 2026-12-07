"""Step 1: train the exact CNN specified in the handout."""

import platform
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

from lab_common import ROOT, SEED, save_json

import numpy as np
import psutil
import tensorflow as tf


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train[..., np.newaxis].astype(np.float32) / 255.0
    x_test = x_test[..., np.newaxis].astype(np.float32) / 255.0

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(8, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
        name="mnist_cnn",
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    start = perf_counter()
    history = model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.1, verbose=2)
    training_seconds = perf_counter() - start
    loss, accuracy = model.evaluate(x_test, y_test, batch_size=64, verbose=0)
    model.save(ROOT / "mnist_model.keras")
    model.export(str(ROOT / "mnist_model"), verbose=False)
    np.save(ROOT / "test_sample.npy", x_test[:1])
    np.savez_compressed(ROOT / "test_data.npz", images=x_test, labels=y_test)
    np.save(ROOT / "calibration_images.npy", x_train[:200])

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "parameters": model.count_params(),
        "training_samples": 54000,
        "validation_samples": 6000,
        "test_samples": len(y_test),
        "epochs": 5,
        "batch_size": 64,
        "test_accuracy": float(accuracy),
        "test_loss": float(loss),
        "training_seconds": training_seconds,
        "sample_label": int(y_test[0]),
        "history": {k: [float(v) for v in values] for k, values in history.history.items()},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(),
            "ram_gib": psutil.virtual_memory().total / 1024**3,
            "tensorflow_intra_threads": 2,
            "tensorflow_inter_threads": 1,
            "tflite_threads": 1,
            "device": "Laptop/desktop CPU; no physical edge board; localhost cloud simulation",
            "packages": {
                name: version(name)
                for name in (
                    "tensorflow",
                    "keras",
                    "numpy",
                    "fastapi",
                    "uvicorn",
                    "requests",
                    "httpx",
                )
            },
        },
    }
    save_json("training.json", results)
    print(f"Test accuracy: {accuracy:.4%}; parameters: {model.count_params():,}")
    print(f"Saved Keras archive, SavedModel, test data and sample (label {y_test[0]}).")


if __name__ == "__main__":
    main()
