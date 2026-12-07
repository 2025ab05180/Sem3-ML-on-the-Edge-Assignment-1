"""Step 3: standalone offline edge benchmark."""

import argparse
import json

from lab_common import ROOT, LiteModel, benchmark_edge, sample, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model.tflite")
    args = parser.parse_args()
    result = benchmark_edge(LiteModel(ROOT / args.model), sample())
    save_json("edge.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "times_ms"}, indent=2))


if __name__ == "__main__":
    main()
