# Lab Experiment 1: Foundations of Edge AI

Course: Machine Learning on the Edge (AIMLCZG535)

Module 1: Foundations of Edge AI | Lab Assignment 1 (5 Marks)

Student name: Arthika G    Student ID: 2025ab05180

Build -> Convert -> Deploy -> Compare

Measured run: 2026-11-20T09:55:46.534228+00:00. This report uses results produced by the accompanying scripts, not the example numbers in the handout. The device is a Windows computer simulating both an edge endpoint and a cloud server. No physical edge board or remote cloud deployment is claimed.

# 1. Aim and experimental setup

The aim is to compare local inference with the same model served over HTTP, and to measure the effect of model conversion, request serialization, concurrency and loss of connectivity. Latency, bandwidth and privacy are considered separately.

| Item | Configuration |
| --- | --- |
| Python / OS | 3.13.5 / Windows-11-10.0.26300-SP0 |
| Processor | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel |
| CPU / memory | 14 physical cores; 20 logical cores; 63.7 GiB RAM |
| Libraries | tensorflow 2.20.0; keras 3.15.1; numpy 2.2.6; fastapi 0.115.12; uvicorn 0.34.2; requests 2.32.3; httpx 0.28.1 |
| Execution | CPU only; TFLite one thread; TensorFlow intra-op 2 / inter-op 1 |
| Dataset | Official MNIST: 54,000 training, 6,000 validation, 10,000 test images |
| Training | Seed 42; five epochs; batch size 64; Adam; sparse categorical cross-entropy |
| HTTP deployment | 127.0.0.1 loopback, FastAPI + uvicorn, one process, shared interpreter lock |
| Baseline | First MNIST test image (true digit 7); 10 warm-ups then 100 serial requests |

# 2. Build

Images are normalized to [0, 1] and reshaped to (N, 28, 28, 1). The handout's exact network is used: Conv2D(8, 3x3, same, ReLU), MaxPool(2x2), Flatten, Dense(32, ReLU), Dense(10, softmax). Its actual parameter count is 80 + 50,208 + 330 = 50,618, not approximately 5,900. The flatten-to-dense layer accounts for most parameters.

Training took 14.09 seconds. The final Keras test accuracy was 97.60% and test loss was 0.0763. The handout's 98.20% is an example, not an observed result here. Neither hyperparameters nor the seed were retuned against the test set to match that number.

| Epoch | Train accuracy (%) | Validation accuracy (%) |
| --- | --- | --- |
| 1 | 90.46 | 96.33 |
| 2 | 95.82 | 97.03 |
| 3 | 96.81 | 97.48 |
| 4 | 97.46 | 97.82 |
| 5 | 97.95 | 97.92 |

# 3. Convert and deploy

The trained model is saved as mnist_model.keras and exported as an actual SavedModel directory, mnist_model. All three TFLite variants come from this same export. model_fp32.tflite uses no optimization; model.tflite uses Optimize.DEFAULT; model_int8.tflite uses 200 training images for representative calibration and TFLITE_BUILTINS_INT8, with uint8 input/output. Integer input is scaled, rounded, clipped and zero-point shifted; output probabilities are dequantized.

Dynamic-range quantization is not an all-integer execution guarantee. Eligible weights are quantized, the external interface is float32, and runtime kernels may use hybrid execution. Full integer uses integer weights and activations, int32 biases and uint8 boundary tensors in this implementation. Tensor dtypes and scales are recorded in results/conversion.json; the tests check that the full-integer model contains no float32 tensors.

The API receives exactly 784 finite normalized numbers. Invalid length, out-of-range pixels and nonfinite values receive HTTP 422. A lock spans input assignment, invocation and output retrieval so different concurrent requests cannot overwrite each other's tensors. Raw images are not logged. The server is bound to loopback only; this lab server is not a production service with TLS, authentication or a deployment SLA.

# 4. Measurement method

A monotonic perf_counter timer is used. Model loading, tensor allocation, health checks and ten warm-up requests are excluded from the baseline. Local latency includes input conversion/copy, invocation, output retrieval and argmax. Client total latency starts before flattening/JSON encoding and ends after response JSON decoding. It therefore includes more than a network-only RTT. A persistent HTTP session avoids repeatedly opening connections. Each request sends the same actual encoded byte buffer that is counted.

Server compute is timed inside the interpreter lock. Queue waiting, API validation, HTTP framing, serialization, scheduling and client decoding remain outside it. Cloud total minus server compute is non-compute overhead, not pure network propagation. Cloud total minus edge local is the requested edge advantage; the two differences need not be equal. Throughput 1000/mean_ms is serial capacity, not measured concurrent capacity.

Baseline latency is for a repeated image after warm-up. The model-comparison experiment instead times each of 10,000 different test images. Runs are short and back-to-back on one shared host; p95 is descriptive, not a hard deadline or a production SLA. No WAN delay, GPU cloud, energy use or physical edge-board performance has been measured.

# 5. Record your results

| Measurement | Measured value | Network / notes |
| --- | --- | --- |
| Local TFLite inference | 0.0099 ms | No; warm mean |
| Cloud server compute only | 0.0467 ms | Inside server; warm mean |
| Cloud total round-trip | 1.8037 ms | HTTP plus encoding/decoding |
| Edge advantage (cloud - local) | 1.7939 ms | Total latency difference |
| Bandwidth per request | 5,687 bytes | Actual JSON request body |

| Quick-reference item | Measured value |
| --- | --- |
| Dynamic TFLite model size | 54.38 KiB (55,680 bytes) |
| SavedModel directory size | 443.74 KiB |
| Keras archive size (separate format) | 622.70 KiB |
| SavedModel / dynamic TFLite compression | 8.16x |
| Keras archive / dynamic TFLite ratio | 11.45x |
| Keras test accuracy | 97.60% (10,000 images) |
| Dynamic TFLite test accuracy | 97.61% (10,000 images) |
| Edge speedup (cloud mean / edge mean) | 183.12x |
| Upload per request | 5,687 bytes |
| Equivalent upload at 30 FPS | 166.61 KiB/s (170.61 kB/s) |
| Edge / cloud prediction | 7 / 7 (match; true label 7) |

KiB means 1,024 bytes; kB means 1,000 bytes. The SavedModel ratio includes graph/export overhead; the Keras archive may additionally contain optimizer state. Neither ratio should be described as weight-only compression. FP32 TFLite is the cleaner like-for-like inference-format baseline.

| Statistic | Edge local | Cloud total |
| --- | --- | --- |
| Mean (ms) | 0.0099 | 1.8037 |
| Median (ms) | 0.0096 | 1.5469 |
| p95 (ms) | 0.0113 | 3.1632 |
| Max (ms) | 0.0121 | 4.0943 |
| Serial capacity (inferences/s) | 101522.8255 | 554.4076 |

Mean non-compute overhead was 1.7571 ms. The JSON upload was 1.81 times the 3,136-byte float32 array, and 7.25 times the original 784-byte grayscale image. The mean response body was 113.2 bytes. These are application-body sizes, excluding HTTP/TCP/IP headers, acknowledgments, retransmissions and TLS. Edge inference sends zero image bytes; model download/update traffic is a separate cost.

![Figure 1. Warm local, server-compute and HTTP-total latency.](../results/latency_comparison.png)

Figure 1. Warm local, server-compute and HTTP-total latency.

# 6. Reflection questions

## R1 - Latency and real-time constraints

600 parts/minute = 10 parts/second, so one part arrives every 100 ms. Edge mean 0.0099 ms meets that budget; cloud mean 1.8037 ms meets it in this localhost test. At the stricter 10 ms threshold, edge mean passes and cloud mean passes. Their p95 values are 0.0113 and 3.1632 ms respectively.

This does not certify either system for pedestrian detection: MNIST is much smaller than an automotive model, and camera capture, preprocessing, actuation, worst-case execution and missed detections are unmeasured. A safety-critical decision should not depend on an uncontrolled WAN or cloud availability. The local safety loop is the appropriate architecture; cloud services can support training and fleet analytics. A remote cloud usually adds WAN delay, but different hardware or batching could alter the compute comparison, so the measured speedup is not a universal lower bound.

## R2 - Privacy and data sovereignty

| Application / regulation | Raw-data risk | On-device design and residual duties |
| --- | --- | --- |
| Home assistant audio in the EU; GDPR Article 25 | Continuous household conversations expose identity, private activity and bystanders. | Detect the wake word locally; discard the rolling audio buffer and send only an intentional command. This implements minimization and privacy by default; lawful basis and retention controls still apply. |
| Bedside monitoring at a US HIPAA-covered hospital | Patient images and signals can be identifiable protected health information. | Compute an alarm locally; do not upload raw streams to a third party. This removes that raw-data disclosure path, not HIPAA duties for stored data, access controls or identifiable alerts. |
| Private-sector elder-care camera in Singapore; PDPA | Room video reveals residents, visitors and sensitive daily routines; overseas storage adds transfer risks. | Detect falls locally and send a minimal authorized alert, without raw video or identifying thumbnails. Consent, purpose limitation, protection and transfer obligations still apply where personal data is processed. |

The lab's cloud request contains the complete image pixels; local inference does not send them. In this experiment, however, loopback traffic stays on the same computer, so an actual cross-border disclosure was not performed. In a remote deployment, keeping raw data on-device eliminates that particular transmission/storage exposure only if telemetry, backups and logs also omit the raw data. It does not automatically eliminate all compliance exposure: labels may remain personal data, devices can be compromised, and encryption does not remove the cloud operator's processing role.

## R3 - Bandwidth economics

Assumption: interpret the question's 50 KB as 50,000 bytes for every transmitted frame at 25 FPS. A keyframe-only size does not define a real H.264 stream's average bitrate without its GOP structure and inter-frame sizes; this is the requested simplified estimate.

| Quantity | Calculation | Result (decimal units) |
| --- | --- | --- |
| All-cloud uplink | 500 x 25 x 50,000 bytes/s | 625,000,000 B/s = 625 MB/s = 5 Gbit/s |
| Edge labels | 500 x 25 x 1 byte/s | 12,500 B/s = 12.5 kB/s = 0.1 Mbit/s |
| Savings | 625,000,000 - 12,500 | 624,987,500 B/s = 4.9999 Gbit/s |
| Reduction | (1 - 1/50,000) x 100 | 99.998%; 50,000x smaller payload |
| Daily cloud payload | 625,000,000 x 86,400 | 54 TB/day |
| Daily label payload | 12,500 x 86,400 | 1.08 GB/day |

If KB meant KiB, the cloud estimate would instead be 640 MB/s = 5.12 Gbit/s; label traffic is unchanged. Real packets also need timestamps, camera IDs and protocol headers, so 1-byte payloads do not imply 1-byte network packets. Batching labels reduces that overhead. The main gains are smaller backhaul links, less centralized ingestion/storage and more tolerance of limited connectivity. Costs do not fall by exactly the same percentage: edge hardware, updates, monitoring and occasional raw event uploads still cost money. Labels alone also lose forensic video detail.

For the actual MNIST experiment, 5,687 bytes/request at 30 FPS is 166.61 KiB/s. This is measured JSON overhead, not an H.264 compression ratio; the two encodings should not be equated.

## R4 - Connectivity and resilience

The automation started its own local server, confirmed a healthy response, ran the online measurements, and terminated that specific process. The ordinary cloud client then exited with code 1 and logged a connection failure. Without restarting the server, local inference succeeded and predicted 7. Logs are retained in results/cloud_unavailable.log and results/edge_offline.log.

Cloud inference requires a functioning client, network path and server; local inference removes the latter two dependencies for this task, but still requires power, a valid installed model and functioning hardware. Offline operation is non-negotiable in an air-gapped industrial control facility, on an underwater inspection robot where radio communication is infeasible, and on a deep-space probe where light-travel time prevents a timely remote control loop.

## R5 - Edge-cloud continuum

The Module 1 tier-selection framework is applied as five questions, one for each of the four constraints plus a resource check: (1) Latency - what decision deadline applies? (2) Bandwidth - how much data must be transferred per decision? (3) Privacy - may identifiable raw data leave the device or jurisdiction? (4) Connectivity - must the decision work without a network? (5) Resources - what compute, storage and multi-device context does the model need?

| Scenario | Five-question assessment | Recommended tier / primary driver |
| --- | --- | --- |
| (a) Always-on keyword spotting | Immediate response; continuous audio; private conversations; must work offline; tiny model fits device. | Edge / privacy. Connectivity and bandwidth reinforce the choice; intentional post-wake queries may use cloud. |
| (b) Monthly patient-outcome analysis | Monthly deadline; large records; regulated patient data; scheduled connectivity is acceptable; benefits from aggregated compute. | Cloud / privacy governs eligibility. Use an authorized compliant region, access controls and de-identification where appropriate. If raw identifiable records cannot leave the hospital, use hospital fog instead. |
| (c) Robot arm collision avoidance | Very tight deadline; continuous sensors; plant-sensitive data; must work during disconnection; local model/control loop feasible. | Edge / latency. A safety-rated local controller remains responsible; fog/cloud can monitor and retrain. |
| (d) Credit-card fraud at a terminal | Transaction-time response; compact records; payment/identity data; intermittent WAN possible; cross-terminal patterns useful. | Fog / latency, assuming a trusted nearby payment gateway serving multiple terminals. Edge provides a restricted offline risk check; cloud contributes global fraud intelligence and authorization. |

The tier choice depends on the stated assumptions, not just the application name. A terminal without a trusted fog gateway must use an edge/cloud combination. A local fraud score does not authorize an offline payment or replace issuer rules. Monthly analysis is not latency-critical, but being batch work does not override patient-data governance. Privacy is the dominant feasibility constraint there, while aggregation/compute motivates using cloud once that constraint is satisfied.

# 7. Extensions for advanced students

## A - Full integer quantization

| Variant | Size (KiB) | Accuracy: first 1,000 | Mean latency: first 1,000 (ms) |
| --- | --- | --- | --- |
| Dynamic range | 54.38 | 979/1000 (97.90%) | 0.0108 |
| Full integer | 54.71 | 980/1000 (98.00%) | 0.0275 |

Full-integer minus dynamic accuracy is +0.10 percentage points on the same first 1,000 test images. The Keras reference on that subset is 97.80%. The calibration generator uses training images only. Both inference paths include boundary conversion and output retrieval, not just interpreter.invoke(). The integer model is not assumed to be smaller or faster: extra boundary operators, kernel choice and small-model overhead can offset the benefit of integer arithmetic on this CPU.

## B - Four concurrent cloud requests

| Run | Requests | Mean / p95 (ms) | Wall time (s) | Throughput (requests/s) |
| --- | --- | --- | --- | --- |
| Serial requests baseline | 100 | 1.804 / 3.163 | 0.181 | 551.86 |
| One async camera (control) | 100 | 3.145 / 4.915 | 0.315 | 317.77 |
| Four async cameras | 400 | 9.145 / 12.602 | 0.933 | 428.78 |

Each camera issues 100 sequential requests; four coroutines run simultaneously after ten warm-ups each. Concurrency is four outstanding requests at most, not a claim of four simultaneous model invocations. Compared with the one-camera async control, four-camera throughput changes by 1.35x and mean per-request latency by 2.91x. Predictions were [7]; the expected digit is 7.

The separate one-camera httpx control reduces the confounding effect of comparing two different client libraries. Total throughput is completed requests divided by wall-clock duration, not 1000 divided by mean per-request latency under concurrency. The single interpreter is serialized by a lock; adding clients does not add compute capacity. Scheduling, HTTP processing and queuing affect per-camera latency. A production service could use a bounded pool of interpreters or workers, batching and backpressure, at the cost of memory, coordination and sometimes additional delay. This small localhost run does not establish a general cloud scaling limit.

## C - FP32 versus dynamic-range INT8

| TFLite format | Correct / 10,000 | Accuracy (%) | Mean latency (ms) | Size (KiB) |
| --- | --- | --- | --- | --- |
| FP32 | 9760 | 97.60 | 0.0141 | 201.08 |
| Dynamic range | 9761 | 97.61 | 0.0119 | 54.38 |
| Full integer (extra) | 9759 | 97.59 | 0.0304 | 54.71 |

![Figure 2. Accuracy, mean latency and file size; full official MNIST test set.](../results/model_comparison.png)

Figure 2. Accuracy, mean latency and file size; full official MNIST test set.

FP32-to-dynamic size reduction is 3.70x; the measured accuracy change is +0.01 percentage points. Dynamic-range INT8 is the required comparison here; full integer is included as an additional bar so the two quantization methods are not confused.

There is no universal acceptable quantization threshold. For a non-safety-critical digit demo, an illustrative pre-agreed rule could require at least 97% top-1 accuracy and at most 0.5 percentage-point loss relative to FP32. These are example acceptance criteria, not a grading rule or a threshold chosen to prove production suitability. A collision detector instead needs application-specific false-negative limits, class-wise recall and worst-case latency; even unchanged aggregate accuracy could hide unacceptable safety errors. A 0.1 percentage-point change here is only ten images, so small differences should not be overinterpreted.

## D - Retry with local fallback

| Test | Observed path | Prediction | Elapsed time |
| --- | --- | --- | --- |
| Server available | cloud | 7 | 5.48 ms total |
| Server stopped, no fallback | Explicit connection error, exit 1 | None | See cloud_unavailable.log |
| Server stopped, local only | Offline TFLite inference | 7 | 0.0129 ms warm mean |
| Server stopped, fallback enabled | edge_fallback | 7 | 4527.48 ms total (cold load included) |

The fallback uses two attempts and a configurable 0.25 s requests timeout in the failure experiment. ConnectionError and Timeout are logged and retried; only after these connectivity failures does it select the local model. HTTP errors, invalid responses and a mismatched model are not silently treated as offline success. Tests also inject a requests.Timeout to verify timeout routing separately from real connection refusal.

A requests timeout is a connect/read inactivity bound, not an overall wall-clock deadline. Health checks, inference requests and retries can each consume time. The real server-down test gets connection refusal, not a measured WAN timeout. The fallback imports TensorFlow and loads the model on demand, so its total delay is much larger than warm edge inference. This demonstrates availability, not a 10 ms safety-grade failover. A real-time design would preload the local model and use an explicit end-to-end deadline or local-first decision path.

# 8. Verification, evidence and limitations

35 automated tests passed without failures or skips. Coverage includes parameter count and dataset splits, quantization scaling/clipping, positive-latency statistics, model identities and dtypes, valid and invalid API input, 40 distinct images under four concurrent clients, retry/timeout behavior, offline fallback, and propagation of HTTP errors. Actual server-up/server-down tests are separate from mocks and are recorded in connectivity.json.

| Requirement | Implementation / measured evidence |
| --- | --- |
| Build | build_model.py; results/training.json; training.log; mnist_model.keras |
| Convert | convert_to_tflite.py; results/conversion.json; all three .tflite files |
| Deploy / compare | local_inference.py; cloud_server.py; cloud_client.py; compare_results.py |
| Section 5 | results/comparison.json; latency_samples.csv; report tables |
| Section 6 R1-R5 | Section 6 of this report, using measured latency and failure behavior |
| Extension A | Full-integer conversion; first 1,000-image evaluation in evaluation.json |
| Extension B | cloud_client.py --concurrent; concurrency.json and concurrency.log |
| Extension C | evaluate_models.py; evaluation.json; model_comparison.png; per-image NPZ evidence |
| Extension D | cloud_client.py --fallback; connectivity.json; online/offline logs |
| Validation | tests/test_lab.py; results/tests.log and tests.xml |

The reference machine is relatively powerful, not a resource-limited microcontroller. No energy, RAM profiling, WAN jitter or production traffic burst was measured. Full TensorFlow is installed for convenience on Windows, so this project's environment size is not the deployable TFLite runtime footprint. The interpreter emits an upstream deprecation warning in TensorFlow 2.20; LiteRT is the future runtime, while this lab pins the working TensorFlow API used by the supplied instructions.

The defensible conclusion is that local inference removes the per-image HTTP path and its raw-data transfer, while cloud/fog can provide aggregation and shared compute. Which tier is appropriate depends on the application's deadlines, data governance, connectivity and model requirements, rather than a claim that one tier is always best.

# 9. Reproduction and references

From the project directory in PowerShell, use a Python 3.13 virtual environment, install requirements.txt, then run .\.venv\Scripts\python.exe run_lab.py. The runner retrains, converts, measures, checks connectivity, tests and rebuilds this report. To reuse existing models, add --skip-training. To rebuild just the report from saved measurements, run make_report.py. Detailed manual commands are in README.md.

[1] BITS Pilani WILP, Lab Experiment 1 - Foundations of Edge AI, supplied assignment handout and LAB-1-Instructions.txt. Primary source for the architecture, required measurements and questions.

[2] Google AI Edge, LiteRT post-training quantization: https://ai.google.dev/edge/litert/models/post_training_quantization

[3] Google AI Edge, full integer quantization: https://ai.google.dev/edge/litert/models/post_training_integer_quant

[4] FastAPI documentation: https://fastapi.tiangolo.com/ ; Requests timeout semantics: https://requests.readthedocs.io/en/latest/user/quickstart/#timeouts

[5] GDPR Article 25, data protection by design/default (text reproduction): https://gdpr-info.eu/art-25-gdpr/ . Official regulation: https://eur-lex.europa.eu/eli/reg/2016/679/oj

[6] US HHS, Summary of the HIPAA Privacy Rule: https://www.hhs.gov/hipaa/for-professionals/privacy/laws-regulations/index.html

[7] Singapore Personal Data Protection Commission, PDPA overview: https://www.pdpc.gov.sg/about/the-legislation/pdpa-overview

[8] MNIST as distributed by tf.keras.datasets.mnist: https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data

Declaration: AI tools were used to assist with code and report drafting. All measurements were obtained by running the included programs on my computer, and the analysis was reviewed by me. - Arthika G (2025ab05180)
