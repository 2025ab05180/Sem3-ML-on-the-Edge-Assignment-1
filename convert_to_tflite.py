"""Step 2 and Extensions A/C: FP32, dynamic range and full-integer conversion."""

from lab_common import ROOT, digest, file_size, save_json

import numpy as np
import tensorflow as tf


def main() -> None:
    calibration = np.load(ROOT / "calibration_images.npy", allow_pickle=False)

    def representative_dataset():
        for image in calibration:
            yield [image[np.newaxis]]

    results = {
        "keras_bytes": file_size(ROOT / "mnist_model.keras"),
        "savedmodel_bytes": file_size(ROOT / "mnist_model"),
        "calibration_images": len(calibration),
        "calibration_source": "First 200 training images; no test images used for calibration",
        "models": {},
    }
    for name, filename in (
        ("fp32", "model_fp32.tflite"),
        ("dynamic", "model.tflite"),
        ("int8", "model_int8.tflite"),
    ):
        converter = tf.lite.TFLiteConverter.from_saved_model(str(ROOT / "mnist_model"))
        if name != "fp32":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if name == "int8":
            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8
        path = ROOT / filename
        path.write_bytes(converter.convert())
        interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        interpreter.allocate_tensors()
        inp = interpreter.get_input_details()[0]
        out = interpreter.get_output_details()[0]
        info = {
            "filename": filename,
            "bytes": file_size(path),
            "sha256": digest(path),
            "input_dtype": np.dtype(inp["dtype"]).name,
            "output_dtype": np.dtype(out["dtype"]).name,
            "input_quantization": [float(inp["quantization"][0]), int(inp["quantization"][1])],
            "output_quantization": [float(out["quantization"][0]), int(out["quantization"][1])],
            "tensor_dtypes": sorted(
                {np.dtype(t["dtype"]).name for t in interpreter.get_tensor_details()}
            ),
        }
        results["models"][name] = info
        print(f"{name}: {info['bytes'] / 1024:.2f} KiB, I/O {info['input_dtype']}")
    save_json("conversion.json", results)


if __name__ == "__main__":
    main()
