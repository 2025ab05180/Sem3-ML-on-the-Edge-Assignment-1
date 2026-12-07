"""Shared data, inference and measurement routines for Lab 1."""

import hashlib
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 42
WARMUP = 10
RUNS = 100


def save_json(name: str, data: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_size(path: Path) -> int:
    return (
        sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        if path.is_dir()
        else path.stat().st_size
    )


def sample() -> np.ndarray:
    x = np.load(ROOT / "test_sample.npy", allow_pickle=False)
    validate_image(x)
    return x


def validate_image(x: np.ndarray) -> None:
    if x.shape != (1, 28, 28, 1):
        raise ValueError(f"Expected shape (1, 28, 28, 1), received {x.shape}")
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError("Pixels must be finite and normalized to [0, 1]")


def quantize(x: np.ndarray, detail: dict) -> np.ndarray:
    dtype = detail["dtype"]
    if np.issubdtype(dtype, np.integer):
        scale, zero = detail["quantization"]
        if scale <= 0:
            raise ValueError("Integer tensor has no positive quantization scale")
        limits = np.iinfo(dtype)
        return np.clip(np.rint(x / scale + zero), limits.min, limits.max).astype(dtype)
    return x.astype(dtype, copy=False)


def dequantize(x: np.ndarray, detail: dict) -> np.ndarray:
    if np.issubdtype(detail["dtype"], np.integer):
        scale, zero = detail["quantization"]
        if scale <= 0:
            raise ValueError("Integer tensor has no positive quantization scale")
        return (x.astype(np.float32) - zero) * scale
    return x


class LiteModel:
    def __init__(self, path: Path = ROOT / "model.tflite"):
        import tensorflow as tf

        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.lock = Lock()
        self.sha256 = digest(path)

    def predict(self, x: np.ndarray) -> dict:
        # One interpreter has mutable tensors: hold the lock through output retrieval.
        with self.lock:
            start = perf_counter()
            self.interpreter.set_tensor(self.input["index"], quantize(x, self.input))
            self.interpreter.invoke()
            scores = dequantize(self.interpreter.get_tensor(self.output["index"]), self.output)[0]
            prediction = int(np.argmax(scores))
            confidence = float(scores[prediction])
            compute_ms = (perf_counter() - start) * 1000
        return {
            "prediction": prediction,
            "confidence": confidence,
            "server_latency_ms": compute_ms,
        }


def statistics(times: list[float]) -> dict:
    if not times or not all(np.isfinite(t) and t > 0 for t in times):
        raise ValueError("Latency observations must be nonempty, positive and finite")
    values = np.asarray(times)
    return {
        "count": len(times),
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(values.max()),
        "serial_throughput_per_s": float(1000 / values.mean()),
    }


def benchmark_edge(model: LiteModel, x: np.ndarray, runs: int = RUNS) -> dict:
    validate_image(x)
    for _ in range(WARMUP):
        model.predict(x)
    times = []
    predictions = []
    for _ in range(runs):
        start = perf_counter()
        result = model.predict(x)
        times.append((perf_counter() - start) * 1000)
        predictions.append(result["prediction"])
    return {
        **statistics(times),
        "prediction": predictions[-1],
        "all_predictions_identical": len(set(predictions)) == 1,
        "confidence": result["confidence"],
        "model_sha256": model.sha256,
        "warmup": WARMUP,
        "times_ms": times,
    }
