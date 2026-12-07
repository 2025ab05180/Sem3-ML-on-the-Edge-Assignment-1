"""Step 5: use identical data, model and timing boundaries for the comparison."""

import argparse

from cloud_client import DEFAULT_URL, benchmark_cloud
from lab_common import LiteModel, benchmark_edge, sample, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()
    x = sample()
    edge = benchmark_edge(LiteModel(), x)
    cloud = benchmark_cloud(x, args.url)
    if edge["prediction"] != cloud["prediction"]:
        raise RuntimeError("Edge and cloud predictions differ")
    results = {
        "edge": edge,
        "cloud": cloud,
        "edge_advantage_ms": cloud["mean_ms"] - edge["mean_ms"],
        "speedup": cloud["mean_ms"] / edge["mean_ms"],
        "predictions_match": True,
    }
    save_json("comparison.json", results)
    print(f"{'Metric':<30} {'Edge':>15} {'Cloud RTT':>15}")
    for name in ("mean_ms", "median_ms", "p95_ms", "max_ms", "serial_throughput_per_s"):
        print(f"{name:<30} {edge[name]:>15.4f} {cloud[name]:>15.4f}")
    print(f"Server compute mean: {cloud['server']['mean_ms']:.4f} ms")
    print(f"Edge speedup: {results['speedup']:.2f}x")
    print(f"JSON upload: {cloud['payload_bytes']} bytes/request")
    print(f"30 FPS: {cloud['at_30_fps_kib_per_s']:.2f} KiB/s")


if __name__ == "__main__":
    main()
