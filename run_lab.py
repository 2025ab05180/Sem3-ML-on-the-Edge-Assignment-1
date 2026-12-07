"""Reproduce all stages and extensions; own and stop only the server started here."""

import argparse
import json
import os
import socket
import subprocess
import sys
from time import monotonic, sleep

from lab_common import ROOT, RESULTS, load_json, save_json

import requests


def run_script(script: str, *args: str, log_name: str | None = None, expected_code: int = 0) -> str:
    command = [sys.executable, "-u", str(ROOT / script), *args]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    output = completed.stdout + completed.stderr
    (RESULTS / (log_name or (script.removesuffix(".py") + ".log"))).write_text(
        output, encoding="utf-8"
    )
    if completed.returncode != expected_code:
        raise RuntimeError(
            f"{script} exited {completed.returncode}, expected {expected_code}\n{output}"
        )
    print(f"{script}: exit {completed.returncode}; log saved", flush=True)
    return output


def wait_for_server(process: subprocess.Popen, url: str) -> None:
    deadline = monotonic() + 60
    with requests.Session() as session:
        session.trust_env = False
        while monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    "Owned cloud server exited during startup; inspect results/server.log"
                )
            try:
                response = session.get(url + "/", timeout=0.5)
                response.raise_for_status()
                if response.json()["status"] == "healthy":
                    return
            except (requests.ConnectionError, requests.Timeout):
                sleep(0.1)
    raise TimeoutError("Cloud server did not become healthy within 60 seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-training", action="store_true", help="Reuse existing trained/converted models"
    )
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if not args.skip_training:
        run_script("build_model.py", log_name="training.log")
        run_script("convert_to_tflite.py", log_name="conversion.log")
    run_script("local_inference.py")
    run_script("evaluate_models.py")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with (RESULTS / "server.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "cloud_server.py"), "--port", str(port)],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_server(server, url)
            run_script("cloud_client.py", "--url", url, log_name="cloud.log")
            run_script("compare_results.py", "--url", url)
            run_script("cloud_client.py", "--url", url, "--concurrent", log_name="concurrency.log")
            run_script(
                "cloud_client.py", "--url", url, "--fallback", log_name="fallback_online.log"
            )
            online = load_json("fallback.json")
            if online["source"] != "cloud":
                raise RuntimeError("Online fallback test did not use cloud")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)
    failure = run_script(
        "cloud_client.py", "--url", url, log_name="cloud_unavailable.log", expected_code=1
    )
    if "Cloud request failed" not in failure:
        raise RuntimeError("Expected explicit cloud connection error not observed")
    run_script("local_inference.py", log_name="edge_offline.log")
    edge_offline = load_json("edge.json")
    run_script(
        "cloud_client.py",
        "--url",
        url,
        "--fallback",
        "--timeout",
        "0.25",
        "--attempts",
        "2",
        log_name="fallback_offline.log",
    )
    offline = load_json("fallback.json")
    if offline["source"] != "edge_fallback":
        raise RuntimeError("Offline fallback test did not select edge")
    if (
        online["prediction"] != offline["prediction"]
        or offline["prediction"] != edge_offline["prediction"]
    ):
        raise RuntimeError("Online, offline and fallback predictions disagree")
    save_json(
        "connectivity.json",
        {
            "server_stopped": server.poll() is not None,
            "cloud_without_fallback_exit_code": 1,
            "edge_without_server": edge_offline,
            "online": online,
            "offline": offline,
            "timeout_s": 0.25,
            "retry_attempts": 2,
            "failure_mode": "Connection refused after terminating the owned localhost server",
        },
    )
    test = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--junitxml", str(RESULTS / "tests.xml")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    (RESULTS / "tests.log").write_text(test.stdout + test.stderr, encoding="utf-8")
    print(test.stdout, flush=True)
    if test.returncode:
        raise RuntimeError("Tests failed; inspect results/tests.log")
    save_json(
        "validation.json", {"pytest_exit_code": test.returncode, "command": "python -m pytest -q"}
    )
    run_script("make_report.py")
    print(
        json.dumps({"report": str(ROOT / "submission" / "Lab_1_Report.pdf"), "status": "complete"})
    )


if __name__ == "__main__":
    main()
