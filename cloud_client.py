"""Step 4b and Extensions B/D: serial/concurrent HTTP and explicit offline fallback."""

import argparse
import asyncio
import json
import logging
from time import perf_counter

from lab_common import (
    ROOT,
    RUNS,
    WARMUP,
    LiteModel,
    digest,
    sample,
    save_json,
    statistics,
)

import httpx
import numpy as np
import requests

LOGGER = logging.getLogger(__name__)
DEFAULT_URL = "http://127.0.0.1:8000"


def payload_bytes(x: np.ndarray) -> bytes:
    return json.dumps({"data": x.flatten().tolist()}, allow_nan=False).encode("utf-8")


def check_server(session: requests.Session, url: str, timeout: float = 5) -> None:
    response = session.get(url + "/", timeout=timeout)
    response.raise_for_status()
    status = response.json()
    if status["status"] != "healthy" or status["model_sha256"] != digest(ROOT / "model.tflite"):
        raise ValueError("Server is not healthy or hosts a different model")


def post_once(session: requests.Session, url: str, x: np.ndarray, timeout: float) -> tuple:
    start = perf_counter()
    body = payload_bytes(x)
    response = session.post(
        url + "/infer", data=body, headers={"Content-Type": "application/json"}, timeout=timeout
    )
    response.raise_for_status()
    result = response.json()
    elapsed = (perf_counter() - start) * 1000
    return result, elapsed, len(body), len(response.content)


def benchmark_cloud(x: np.ndarray, url: str = DEFAULT_URL, runs: int = RUNS) -> dict:
    times, server_times, predictions, response_sizes = [], [], [], []
    with requests.Session() as session:
        session.trust_env = False
        check_server(session, url)
        for _ in range(WARMUP):
            post_once(session, url, x, 10)
        wall_start = perf_counter()
        for _ in range(runs):
            result, elapsed, sent_bytes, received_bytes = post_once(session, url, x, 10)
            times.append(elapsed)
            server_times.append(result["server_latency_ms"])
            predictions.append(result["prediction"])
            response_sizes.append(received_bytes)
        wall_seconds = perf_counter() - wall_start
    return {
        **statistics(times),
        "server": statistics(server_times),
        "mean_non_compute_ms": float(np.mean(np.asarray(times) - server_times)),
        "prediction": predictions[-1],
        "all_predictions_identical": len(set(predictions)) == 1,
        "confidence": result["confidence"],
        "payload_bytes": sent_bytes,
        "mean_response_body_bytes": float(np.mean(response_sizes)),
        "raw_float32_bytes": x.nbytes,
        "at_30_fps_kib_per_s": sent_bytes * 30 / 1024,
        "wall_seconds": wall_seconds,
        "wall_throughput_per_s": runs / wall_seconds,
        "warmup": WARMUP,
        "connection_policy": "Persistent requests.Session; environment proxies disabled",
        "url": url,
        "times_ms": times,
        "server_times_ms": server_times,
    }


async def benchmark_concurrent(x: np.ndarray, url: str, concurrency: int = 4) -> dict:
    observations = []
    headers = {"Content-Type": "application/json"}
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=10, trust_env=False, limits=limits) as client:
        health = await client.get(url + "/")
        health.raise_for_status()
        if health.json()["model_sha256"] != digest(ROOT / "model.tflite"):
            raise ValueError("Concurrent benchmark server model differs from the local model")

        async def worker(count: int, record: bool) -> None:
            for _ in range(count):
                start = perf_counter()
                body = payload_bytes(x)
                response = await client.post(url + "/infer", content=body, headers=headers)
                response.raise_for_status()
                result = response.json()
                elapsed = (perf_counter() - start) * 1000
                if record:
                    observations.append(
                        (elapsed, result["server_latency_ms"], result["prediction"])
                    )

        await asyncio.gather(*(worker(WARMUP, False) for _ in range(concurrency)))
        start = perf_counter()
        await asyncio.gather(*(worker(RUNS, True) for _ in range(concurrency)))
        wall_seconds = perf_counter() - start
    times = [r[0] for r in observations]
    return {
        **statistics(times),
        "concurrency": concurrency,
        "requests_per_camera": RUNS,
        "warmup_per_camera": WARMUP,
        "wall_seconds": wall_seconds,
        "wall_throughput_per_s": len(times) / wall_seconds,
        "predictions": sorted({r[2] for r in observations}),
        "server": statistics([r[1] for r in observations]),
        "times_ms": times,
        "connection_policy": "Persistent httpx.AsyncClient, one or four closed-loop cameras",
    }


def infer_with_fallback(x: np.ndarray, url: str, timeout: float = 0.5, attempts: int = 2) -> dict:
    if timeout <= 0 or attempts < 1:
        raise ValueError("timeout must be positive and attempts must be at least one")
    start = perf_counter()
    with requests.Session() as session:
        session.trust_env = False
        for attempt in range(1, attempts + 1):
            try:
                check_server(session, url, timeout)
                result, elapsed, _, _ = post_once(session, url, x, timeout)
                LOGGER.info("Cloud inference succeeded on attempt %d", attempt)
                return {
                    **result,
                    "source": "cloud",
                    "attempts": attempt,
                    "request_ms": elapsed,
                    "total_ms": (perf_counter() - start) * 1000,
                }
            except (requests.ConnectionError, requests.Timeout) as error:
                LOGGER.warning("Cloud attempt %d/%d failed: %s", attempt, attempts, error)
    LOGGER.warning("Cloud unavailable; selecting local TFLite fallback (cold model load included)")
    result = LiteModel().predict(x)
    return {
        **result,
        "source": "edge_fallback",
        "attempts": attempts,
        "total_ms": (perf_counter() - start) * 1000,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--concurrent", action="store_true")
    parser.add_argument("--fallback", action="store_true")
    parser.add_argument("--timeout", type=float, default=0.5)
    parser.add_argument("--attempts", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    x = sample()
    if args.fallback:
        result = infer_with_fallback(x, args.url, args.timeout, args.attempts)
        name = "fallback.json"
    elif args.concurrent:
        result = {
            "single_async": asyncio.run(benchmark_concurrent(x, args.url, 1)),
            "four_cameras": asyncio.run(benchmark_concurrent(x, args.url, 4)),
        }
        name = "concurrency.json"
    else:
        result = benchmark_cloud(x, args.url)
        name = "cloud.json"
    save_json(name, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        LOGGER.error("Cloud request failed. Start cloud_server.py or use --fallback. %s", error)
        raise SystemExit(1) from error
