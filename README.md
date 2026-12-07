# Lab 1 - Foundations of Edge AI

This project implements the supplied **Build -> Convert -> Deploy -> Compare**
experiment, answers Sections 5 and 6, and implements **all four extensions A-D**.
It uses the handout's exact CNN and genuine local measurements. A localhost API
simulates the cloud; this is not a real WAN or physical edge-board experiment.

## Start here

- Read [the PDF report](submission/Lab_1_Report.pdf).
- [The editable Word report](submission/Lab_1_Report.docx) includes ARTHIKA G,
  student ID 2025AB05180, and AIMLC ZG535 - MACHINE LEARNING ON THE EDGE.
- The [submission ZIP](submission/Lab_1_Submission.zip) contains the report, code,
  models, test data and measured evidence, but not the virtual environment.
- Check your course's assistance/submission rules and revise the reflections in
  language you can explain. AI assistance is disclosed, not disguised.
- The handout does not give the exact lecture wording of its five-question
  framework. The report labels its working interpretation; reconcile it with
  your webinar notes before submission.
- After editing the Word document, export it as PDF in Word and update the ZIP
  if submitting the archive. Re-running `make_report.py` overwrites generated
  reports from code and measurements; it does not preserve manual Word edits.

## Reproduce everything (Windows PowerShell)

Tested with Python **3.13.5** and TensorFlow **2.20.0**. Do not use the default
Python 3.14 installation with these pinned dependencies.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip freeze | Out-File -Encoding ascii requirements-lock.txt
.\.venv\Scripts\python.exe run_lab.py
```

The first training run downloads public MNIST through Keras. Training takes five
epochs, with seed 42 and no tuning on the test set. The runner uses an available
loopback port and stops **only its own** server, including on errors. It runs:

1. Training and SavedModel export.
2. FP32, dynamic-range and full-integer conversion.
3. Standalone local inference and evaluation on all 10,000 test images.
4. Serial HTTP comparison, one-camera async control and four-camera load.
5. Real server-up and server-down checks, with and without local fallback.
6. Automated tests and report/ZIP generation.

To reuse the trained models:

```powershell
.\.venv\Scripts\python.exe run_lab.py --skip-training
```

The training run's measured environment is in `results\training.json`. Direct
dependencies are pinned in `requirements.txt`; `requirements-lock.txt` records
all packages from the verified environment. To recreate that exact package set,
install with `-r requirements-lock.txt` instead. Hardware, OS scheduling and
library kernels can still change timings and training results across machines.

## Manual stages

```powershell
.\.venv\Scripts\python.exe build_model.py
.\.venv\Scripts\python.exe convert_to_tflite.py
.\.venv\Scripts\python.exe local_inference.py
```

Terminal 1:

```powershell
.\.venv\Scripts\python.exe cloud_server.py
```

Terminal 2:

```powershell
.\.venv\Scripts\python.exe cloud_client.py
.\.venv\Scripts\python.exe compare_results.py
.\.venv\Scripts\python.exe cloud_client.py --concurrent
.\.venv\Scripts\python.exe evaluate_models.py
.\.venv\Scripts\python.exe cloud_client.py --fallback --timeout 0.25 --attempts 2
```

Then press **Ctrl+C in Terminal 1**, and repeat these in Terminal 2:

```powershell
.\.venv\Scripts\python.exe cloud_client.py
# Expected: explicit connection failure and nonzero exit status.
.\.venv\Scripts\python.exe local_inference.py
# Expected: successful local prediction without a server.
.\.venv\Scripts\python.exe cloud_client.py --fallback --timeout 0.25 --attempts 2
# Expected: two logged connection failures followed by edge_fallback.
```

The normal client does **not** silently fall back; `--fallback` opts into Extension
D. HTTP errors and invalid responses remain errors. Requests timeout applies to
connect/read operations, not to the entire sequence of retries. The local model
is loaded on demand; this is an availability demo, not safety-grade low-latency
failover.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m compileall -q -x "\.venv" .
.\.venv\Scripts\python.exe -m pip check
```

Run training/conversion before the model-backed tests. No tests silently skip
missing model artifacts. Tests check preprocessing/quantization, model formats,
API validation, thread safety using different images, retry behavior, timeout
handling and error propagation. The full runner additionally records actual
network-process failure tests.

TensorFlow 2.20 emits a TFLite interpreter deprecation warning; the pinned API
still works. LiteRT migration is outside this assignment. Upstream graph and
third-party deprecation warnings are retained in the logs rather than hidden.

## Evidence and interpretation

- `results\comparison.json`: canonical Section 5 measurements, all 100 timings.
- `results\latency_samples.csv`: the same timings in spreadsheet-friendly form.
- `results\training.json`: accuracy, full training history and environment.
- `results\conversion.json`: exact bytes, dtypes, quantization scales and hashes.
- `results\evaluation.json`: accuracy/latency on 1,000 and 10,000 test images.
- `results\*_evaluation.npz`: per-image predictions and measured timings.
- `results\concurrency.json`: one vs four cameras, p95 and actual wall throughput.
- `results\connectivity.json`: genuine success/failure/fallback outcomes.
- `results\*.log`, `tests.xml`: execution and test evidence.
- `results\manifest.json`: SHA-256 evidence/package integrity manifest.

Important distinctions:

- The specified architecture has **50,618**, not approximately 5,900 parameters.
- A `.keras` archive and a SavedModel directory are different formats; both sizes
  are reported. FP32 TFLite is a cleaner weight-compression comparison.
- Dynamic-range quantization is **not** the same as full integer quantization.
- Actual JSON body length is measured; 784 float32 values are only 3,136 bytes
  before JSON serialization. Network headers are not included in body sizes.
- Cloud total minus server compute includes queues, serialization and software
  overhead, not just propagation delay.
- The same dynamic-range model and test sample are used at both endpoints.
- The API's interpreter lock covers input, invoke and output; no tensor race.
- A persistent connection is used, and warm-up/model loading are excluded from
  the normal benchmark. Cold fallback time is reported separately.
- `1000 / mean_ms` is serial capacity. Concurrent throughput uses completed
  requests divided by total elapsed time.
- Privacy-by-design removes particular raw-data disclosure paths; it does not
  automatically establish GDPR, HIPAA or PDPA compliance.

Rebuild reports from a completed measured run with:

```powershell
.\.venv\Scripts\python.exe make_report.py
```

Results will reflect the existing JSON evidence; missing/failed test evidence is
an error. Do not replace measurements with the handout's illustrative output.
