"""Unit and model-backed integration tests; run after training and conversion."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest
import requests
from fastapi.testclient import TestClient

import cloud_client
from cloud_server import app
from lab_common import (
    ROOT,
    LiteModel,
    dequantize,
    load_json,
    quantize,
    sample,
    statistics,
    validate_image,
)


@pytest.fixture(scope="module")
def api():
    with TestClient(app) as client:
        yield client


def test_training_architecture_and_split():
    record = load_json("training.json")
    assert record["parameters"] == 50618
    assert record["training_samples"] + record["validation_samples"] == 60000
    assert record["test_samples"] == 10000
    assert record["epochs"] == 5
    # A sanity check for a genuinely trained digit model, not an invented grading threshold.
    assert record["test_accuracy"] >= 0.95


def test_quantization_clips_instead_of_wrapping():
    detail = {"dtype": np.uint8, "quantization": (0.5, 128)}
    encoded = quantize(np.array([-100.0, -1.0, 0.0, 1.0, 100.0]), detail)
    np.testing.assert_array_equal(encoded, [0, 126, 128, 130, 255])
    np.testing.assert_allclose(dequantize(encoded[1:4], detail), [-1.0, 0.0, 1.0])


@pytest.mark.parametrize("operation", [quantize, dequantize])
def test_missing_integer_scale_is_error(operation):
    with pytest.raises(ValueError, match="positive"):
        operation(np.zeros(1), {"dtype": np.uint8, "quantization": (0.0, 0)})


@pytest.mark.parametrize("values", [[], [0.0], [-1.0], [float("nan")]])
def test_invalid_statistics(values):
    with pytest.raises(ValueError):
        statistics(values)


def test_statistics_exact():
    result = statistics([1.0, 2.0, 3.0, 4.0])
    assert result["mean_ms"] == 2.5
    assert result["median_ms"] == 2.5
    assert result["p95_ms"] == pytest.approx(3.85)
    assert result["serial_throughput_per_s"] == 400


@pytest.mark.parametrize("value", [-1.0, 1.1, float("nan"), float("inf")])
def test_invalid_image_values(value):
    x = np.zeros((1, 28, 28, 1), dtype=np.float32)
    x[0, 0, 0, 0] = value
    with pytest.raises(ValueError):
        validate_image(x)


def test_invalid_image_shape():
    with pytest.raises(ValueError):
        validate_image(np.zeros((28, 28)))


def test_model_formats_and_predictions():
    conversion = load_json("conversion.json")
    for name, row in conversion["models"].items():
        model = LiteModel(ROOT / row["filename"])
        assert model.sha256 == row["sha256"]
        assert model.predict(sample())["prediction"] == load_json("training.json")["sample_label"]
        if name == "int8":
            assert model.input["dtype"] == np.uint8
            assert model.output["dtype"] == np.uint8
            assert "float32" not in row["tensor_dtypes"]
        else:
            assert model.input["dtype"] == np.float32
    assert conversion["models"]["dynamic"]["bytes"] < conversion["models"]["fp32"]["bytes"]


def test_health_and_valid_request(api):
    assert api.get("/").json()["status"] == "healthy"
    response = api.post("/infer", json={"data": sample().flatten().tolist()})
    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] == 7
    assert 0 <= result["confidence"] <= 1
    assert result["server_latency_ms"] > 0
    assert result["raw_float32_bytes"] == 784 * 4
    assert len(cloud_client.payload_bytes(sample())) != result["raw_float32_bytes"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"data": []},
        {"data": [0.0] * 783},
        {"data": [0.0] * 785},
        {"data": [0.0] * 783 + [-0.1]},
        {"data": [0.0] * 783 + [1.1]},
        {"data": [0.0] * 783 + ["0.5"]},
        {"data": [0.0] * 783 + [True]},
        {"data": [0.0] * 784, "unexpected": "field"},
    ],
)
def test_invalid_api_input_returns_422(api, body):
    assert api.post("/infer", json=body).status_code == 422


def test_nonfinite_api_values_return_422(api):
    for value in ("NaN", "Infinity", "-Infinity"):
        body = '{"data": [' + ", ".join(["0.0"] * 783 + [value]) + "]}"
        assert (
            api.post(
                "/infer", content=body, headers={"Content-Type": "application/json"}
            ).status_code
            == 422
        )


def test_concurrent_different_images_have_no_tensor_race(api):
    with np.load(ROOT / "test_data.npz", allow_pickle=False) as data:
        images = data["images"][:40]
    model = LiteModel()
    expected = [model.predict(image[np.newaxis])["prediction"] for image in images]

    def predict(image):
        response = api.post("/infer", json={"data": image.flatten().tolist()})
        response.raise_for_status()
        return response.json()["prediction"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(predict, images))
    assert actual == expected


def test_fallback_success_does_not_load_local_model(monkeypatch):
    monkeypatch.setattr(cloud_client, "check_server", lambda *args: None)
    monkeypatch.setattr(cloud_client, "post_once", lambda *args: ({"prediction": 7}, 1.0, 20, 20))
    model = Mock(side_effect=AssertionError("Local model should not be loaded"))
    monkeypatch.setattr(cloud_client, "LiteModel", model)
    assert cloud_client.infer_with_fallback(sample(), "http://unused")["source"] == "cloud"
    model.assert_not_called()


@pytest.mark.parametrize(
    "error", [requests.Timeout("timeout"), requests.ConnectionError("offline")]
)
def test_fallback_retries_and_logs(monkeypatch, caplog, error):
    check = Mock(side_effect=error)
    monkeypatch.setattr(cloud_client, "check_server", check)
    result = cloud_client.infer_with_fallback(sample(), "http://unused", attempts=2)
    assert check.call_count == 2
    assert result["source"] == "edge_fallback"
    assert result["prediction"] == 7
    assert "selecting local" in caplog.text


def test_http_errors_are_not_hidden_by_fallback(monkeypatch):
    monkeypatch.setattr(
        cloud_client, "check_server", Mock(side_effect=requests.HTTPError("HTTP 500"))
    )
    with pytest.raises(requests.HTTPError):
        cloud_client.infer_with_fallback(sample(), "http://unused")


@pytest.mark.parametrize("timeout,attempts", [(0, 2), (-1, 2), (1, 0)])
def test_invalid_fallback_settings(timeout, attempts):
    with pytest.raises(ValueError):
        cloud_client.infer_with_fallback(sample(), "http://unused", timeout, attempts)


def test_async_entrypoint_exists():
    assert asyncio.iscoroutinefunction(cloud_client.benchmark_concurrent)
