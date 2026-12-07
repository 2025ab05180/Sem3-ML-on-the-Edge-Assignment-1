"""Extensions A/C: evaluate shared images and produce the required three-metric chart."""

from time import perf_counter

from lab_common import ROOT, RESULTS, WARMUP, LiteModel, save_json, statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


def main() -> None:
    with np.load(ROOT / "test_data.npz", allow_pickle=False) as data:
        images, labels = data["images"], data["labels"]
    keras_model = tf.keras.models.load_model(ROOT / "mnist_model.keras")
    keras_predictions = np.argmax(keras_model.predict(images[:1000], verbose=0), axis=1)
    results = {
        "first_1000_keras_accuracy": float(np.mean(keras_predictions == labels[:1000])),
        "test_selection": "Official MNIST test order, identical images for all variants",
        "models": {},
    }
    for name, filename in (
        ("fp32", "model_fp32.tflite"),
        ("dynamic", "model.tflite"),
        ("int8", "model_int8.tflite"),
    ):
        model = LiteModel(ROOT / filename)
        for _ in range(WARMUP):
            model.predict(images[:1])
        predictions, times = [], []
        for image in images:
            start = perf_counter()
            result = model.predict(image[np.newaxis])
            times.append((perf_counter() - start) * 1000)
            predictions.append(result["prediction"])
        predictions = np.asarray(predictions)
        record = {
            "test_images": len(images),
            "correct": int(np.sum(predictions == labels)),
            "accuracy": float(np.mean(predictions == labels)),
            "first_1000_correct": int(np.sum(predictions[:1000] == labels[:1000])),
            "first_1000_accuracy": float(np.mean(predictions[:1000] == labels[:1000])),
            "first_1000_latency": statistics(times[:1000]),
            "latency": statistics(times),
            "bytes": (ROOT / filename).stat().st_size,
            "sha256": model.sha256,
        }
        results["models"][name] = record
        np.savez_compressed(
            RESULTS / f"{name}_evaluation.npz", predictions=predictions, times_ms=times
        )
        print(
            f"{name}: {record['correct']}/10000 = {record['accuracy']:.2%}, "
            f"mean {record['latency']['mean_ms']:.4f} ms"
        )
    save_json("evaluation.json", results)
    names = ["FP32", "Dynamic range", "Full integer"]
    rows = list(results["models"].values())
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, values, title, unit in zip(
        axes,
        [
            [r["accuracy"] * 100 for r in rows],
            [r["latency"]["mean_ms"] for r in rows],
            [r["bytes"] / 1024 for r in rows],
        ],
        ["Top-1 accuracy (10,000 test images)", "Mean warm inference latency", "TFLite file size"],
        ["Accuracy (%)", "Latency (ms)", "Size (KiB)"],
    ):
        bars = ax.bar(names, values, color=["#476A9C", "#38846E", "#C18B36"])
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(unit)
        ax.set_ylim(0, max(values) * 1.18)
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("MNIST CNN: same weights, three deployment formats")
    fig.tight_layout()
    fig.savefig(RESULTS / "model_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
