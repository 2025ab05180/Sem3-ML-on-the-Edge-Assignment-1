"""Generate the report, charts, evidence CSV and submission ZIP from measured results."""

import csv
import platform
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from lab_common import ROOT, RESULTS, digest, load_json, save_json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

SUBMISSION = ROOT / "submission"


class Report:
    def __init__(self):
        self.document = Document()
        section = self.document.sections[0]
        section.top_margin = section.bottom_margin = Inches(0.7)
        section.left_margin = section.right_margin = Inches(0.7)
        self.document.styles["Normal"].font.name = "Calibri"
        self.document.styles["Normal"].font.size = Pt(10)
        self.document.core_properties.title = "Lab 1 - Foundations of Edge AI"
        self.document.core_properties.author = "Arthika G (2025ab05180)"
        self.styles = getSampleStyleSheet()
        self.styles.add(
            ParagraphStyle(
                name="Cell", fontName="Helvetica", fontSize=8, leading=10, alignment=TA_LEFT
            )
        )
        self.styles["BodyText"].fontSize = 10
        self.styles["BodyText"].leading = 14
        self.flow = []
        self.markdown = []

    def heading(self, text: str, level: int = 1) -> None:
        self.document.add_heading(text, level)
        self.flow.append(Paragraph(escape(text), self.styles[f"Heading{level}"]))
        self.markdown.extend(["#" * level + " " + text, ""])

    def paragraph(self, text: str) -> None:
        self.document.add_paragraph(text)
        self.flow.extend([Paragraph(escape(text), self.styles["BodyText"]), Spacer(1, 6)])
        self.markdown.extend([text, ""])

    def table(self, headers: list[str], rows: list[list[str]]) -> None:
        table = self.document.add_table(rows=1, cols=len(headers))
        table.style = "Light Shading Accent 1"
        for cell, value in zip(table.rows[0].cells, headers):
            cell.text = str(value)
        for row in rows:
            for cell, value in zip(table.add_row().cells, row):
                cell.text = str(value)
        self.document.add_paragraph()
        data = [
            [Paragraph(escape(str(value)), self.styles["Cell"]) for value in row]
            for row in [headers, *rows]
        ]
        pdf_table = Table(data, colWidths=[6.85 * inch / len(headers)] * len(headers), repeatRows=1)
        pdf_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#BBBBBB")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        self.flow.extend([pdf_table, Spacer(1, 10)])
        self.markdown.append("| " + " | ".join(headers) + " |")
        self.markdown.append("| " + " | ".join(["---"] * len(headers)) + " |")
        self.markdown.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        self.markdown.append("")

    def image(self, path: Path, caption: str) -> None:
        self.document.add_picture(str(path), width=Inches(6.7))
        self.flow.append(Image(str(path), width=6.85 * inch, height=2.28 * inch))
        self.markdown.extend([f"![{caption}](../results/{path.name})", ""])
        self.paragraph(caption)

    def save(self) -> None:
        SUBMISSION.mkdir(exist_ok=True)
        self.document.save(SUBMISSION / "Lab_1_Report.docx")
        (SUBMISSION / "Lab_1_Report.md").write_text("\n".join(self.markdown), encoding="utf-8")

        def footer(canvas, document):
            canvas.setFont("Helvetica", 8)
            canvas.drawString(
                0.7 * inch,
                0.4 * inch,
                "AIMLCZG535 Lab 1 | Arthika G (2025ab05180)",
            )
            canvas.drawRightString(A4[0] - 0.7 * inch, 0.4 * inch, f"Page {document.page}")

        SimpleDocTemplate(
            str(SUBMISSION / "Lab_1_Report.pdf"),
            pagesize=A4,
            leftMargin=0.7 * inch,
            rightMargin=0.7 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch,
            title="Lab 1 - Foundations of Edge AI",
            author="Arthika G (2025ab05180)",
        ).build(self.flow, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    training = load_json("training.json")
    conversion = load_json("conversion.json")
    comparison = load_json("comparison.json")
    evaluation = load_json("evaluation.json")
    concurrency = load_json("concurrency.json")
    connectivity = load_json("connectivity.json")
    validation = load_json("validation.json")
    if validation["pytest_exit_code"] != 0:
        raise RuntimeError("Do not generate a completed report from failing tests")
    tests = ET.parse(RESULTS / "tests.xml").getroot()
    suites = list(tests.iter("testsuite"))
    test_count = sum(int(s.attrib["tests"]) for s in suites)
    if any(int(s.attrib.get(key, 0)) for s in suites for key in ("errors", "failures", "skipped")):
        raise RuntimeError("Submission requires passing, non-skipped tests")

    edge, cloud = comparison["edge"], comparison["cloud"]
    fp32, dynamic, integer = [evaluation["models"][k] for k in ("fp32", "dynamic", "int8")]
    single, four = concurrency["single_async"], concurrency["four_cameras"]
    env = training["environment"]
    size = conversion["models"]["dynamic"]["bytes"]
    def f(value: float) -> str:
        return f"{value:.4f}"

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    series = [edge, cloud["server"], cloud]
    labels = ["Edge local", "Server compute", "Cloud total"]
    for ax, key, title in zip(
        axes, ["mean_ms", "median_ms", "p95_ms"], ["Mean", "Median", "95th percentile"]
    ):
        bars = ax.bar(labels, [s[key] for s in series], color=["#38846E", "#476A9C", "#C18B36"])
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
        ax.set_title(title)
        ax.set_ylabel("Latency (ms)")
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylim(0, max(s[key] for s in series) * 1.22)
    fig.suptitle("100 warm requests; localhost simulation, not a WAN measurement")
    fig.tight_layout()
    fig.savefig(RESULTS / "latency_comparison.png", dpi=180)
    plt.close(fig)
    with (RESULTS / "latency_samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "edge_ms", "cloud_total_ms", "server_compute_ms"])
        writer.writerows(
            (i, e, c, s)
            for i, (e, c, s) in enumerate(
                zip(edge["times_ms"], cloud["times_ms"], cloud["server_times_ms"]), 1
            )
        )

    report = Report()
    report.heading("Lab Experiment 1: Foundations of Edge AI")
    report.paragraph("Course: Machine Learning on the Edge (AIMLCZG535)")
    report.paragraph("Module 1: Foundations of Edge AI | Lab Assignment 1 (5 Marks)")
    report.paragraph("Student name: Arthika G    Student ID: 2025ab05180")
    report.paragraph("Build -> Convert -> Deploy -> Compare")
    report.paragraph(
        f"Measured run: {training['timestamp_utc']}. This report uses results produced by the "
        "accompanying scripts, not the example numbers in the handout. The device is a Windows "
        "computer simulating both an edge endpoint and a cloud server. No physical edge board "
        "or remote cloud deployment is claimed."
    )
    report.heading("1. Aim and experimental setup")
    report.paragraph(
        "The aim is to compare local inference with the same model served over HTTP, and to "
        "measure the effect of model conversion, request serialization, concurrency and loss of "
        "connectivity. Latency, bandwidth and privacy are considered separately."
    )
    report.table(
        ["Item", "Configuration"],
        [
            ["Python / OS", f"{env['python']} / {env['platform']}"],
            ["Processor", env["processor"]],
            [
                "CPU / memory",
                f"{env['physical_cores']} physical cores; {env['logical_cores']} logical cores; {env['ram_gib']:.1f} GiB RAM",
            ],
            ["Libraries", "; ".join(f"{k} {v}" for k, v in env["packages"].items())],
            ["Execution", "CPU only; TFLite one thread; TensorFlow intra-op 2 / inter-op 1"],
            ["Dataset", "Official MNIST: 54,000 training, 6,000 validation, 10,000 test images"],
            [
                "Training",
                "Seed 42; five epochs; batch size 64; Adam; sparse categorical cross-entropy",
            ],
            [
                "HTTP deployment",
                "127.0.0.1 loopback, FastAPI + uvicorn, one process, shared interpreter lock",
            ],
            [
                "Baseline",
                "First MNIST test image (true digit 7); 10 warm-ups then 100 serial requests",
            ],
        ],
    )
    report.heading("2. Build")
    report.paragraph(
        "Images are normalized to [0, 1] and reshaped to (N, 28, 28, 1). The handout's exact "
        "network is used: Conv2D(8, 3x3, same, ReLU), MaxPool(2x2), Flatten, Dense(32, ReLU), "
        "Dense(10, softmax). Its actual parameter count is 80 + 50,208 + 330 = 50,618, not "
        "approximately 5,900. The flatten-to-dense layer accounts for most parameters."
    )
    report.paragraph(
        f"Training took {training['training_seconds']:.2f} seconds. The final Keras test accuracy "
        f"was {training['test_accuracy'] * 100:.2f}% and test loss was {training['test_loss']:.4f}. "
        "The handout's 98.20% is an example, not an observed result here. Neither hyperparameters "
        "nor the seed were retuned against the test set to match that number."
    )
    report.table(
        ["Epoch", "Train accuracy (%)", "Validation accuracy (%)"],
        [
            [str(i + 1), f"{a * 100:.2f}", f"{v * 100:.2f}"]
            for i, (a, v) in enumerate(
                zip(training["history"]["accuracy"], training["history"]["val_accuracy"])
            )
        ],
    )
    report.heading("3. Convert and deploy")
    report.paragraph(
        "The trained model is saved as mnist_model.keras and exported as an actual SavedModel "
        "directory, mnist_model. All three TFLite variants come from this same export. "
        "model_fp32.tflite uses no optimization; model.tflite uses Optimize.DEFAULT; "
        "model_int8.tflite uses 200 training images for representative calibration and "
        "TFLITE_BUILTINS_INT8, with uint8 input/output. Integer input is scaled, rounded, "
        "clipped and zero-point shifted; output probabilities are dequantized."
    )
    report.paragraph(
        "Dynamic-range quantization is not an all-integer execution guarantee. Eligible weights "
        "are quantized, the external interface is float32, and runtime kernels may use hybrid "
        "execution. Full integer uses integer weights and activations, int32 biases and uint8 "
        "boundary tensors in this implementation. Tensor dtypes and scales are recorded in "
        "results/conversion.json; the tests check that the full-integer model contains no float32 tensors."
    )
    report.paragraph(
        "The API receives exactly 784 finite normalized numbers. Invalid length, out-of-range "
        "pixels and nonfinite values receive HTTP 422. A lock spans input assignment, invocation "
        "and output retrieval so different concurrent requests cannot overwrite each other's "
        "tensors. Raw images are not logged. The server is bound to loopback only; this lab "
        "server is not a production service with TLS, authentication or a deployment SLA."
    )
    report.heading("4. Measurement method")
    report.paragraph(
        "A monotonic perf_counter timer is used. Model loading, tensor allocation, health checks "
        "and ten warm-up requests are excluded from the baseline. Local latency includes input "
        "conversion/copy, invocation, output retrieval and argmax. Client total latency starts "
        "before flattening/JSON encoding and ends after response JSON decoding. It therefore "
        "includes more than a network-only RTT. A persistent HTTP session avoids repeatedly "
        "opening connections. Each request sends the same actual encoded byte buffer that is counted."
    )
    report.paragraph(
        "Server compute is timed inside the interpreter lock. Queue waiting, API validation, "
        "HTTP framing, serialization, scheduling and client decoding remain outside it. "
        "Cloud total minus server compute is non-compute overhead, not pure network propagation. "
        "Cloud total minus edge local is the requested edge advantage; the two differences "
        "need not be equal. Throughput 1000/mean_ms is serial capacity, not measured concurrent capacity."
    )
    report.paragraph(
        "Baseline latency is for a repeated image after warm-up. The model-comparison experiment "
        "instead times each of 10,000 different test images. Runs are short and back-to-back on "
        "one shared host; p95 is descriptive, not a hard deadline or a production SLA. No WAN "
        "delay, GPU cloud, energy use or physical edge-board performance has been measured."
    )
    report.heading("5. Record your results")
    report.table(
        ["Measurement", "Measured value", "Network / notes"],
        [
            ["Local TFLite inference", f"{f(edge['mean_ms'])} ms", "No; warm mean"],
            [
                "Cloud server compute only",
                f"{f(cloud['server']['mean_ms'])} ms",
                "Inside server; warm mean",
            ],
            ["Cloud total round-trip", f"{f(cloud['mean_ms'])} ms", "HTTP plus encoding/decoding"],
            [
                "Edge advantage (cloud - local)",
                f"{f(comparison['edge_advantage_ms'])} ms",
                "Total latency difference",
            ],
            [
                "Bandwidth per request",
                f"{cloud['payload_bytes']:,} bytes",
                "Actual JSON request body",
            ],
        ],
    )
    report.table(
        ["Quick-reference item", "Measured value"],
        [
            ["Dynamic TFLite model size", f"{size / 1024:.2f} KiB ({size:,} bytes)"],
            ["SavedModel directory size", f"{conversion['savedmodel_bytes'] / 1024:.2f} KiB"],
            ["Keras archive size (separate format)", f"{conversion['keras_bytes'] / 1024:.2f} KiB"],
            [
                "SavedModel / dynamic TFLite compression",
                f"{conversion['savedmodel_bytes'] / size:.2f}x",
            ],
            ["Keras archive / dynamic TFLite ratio", f"{conversion['keras_bytes'] / size:.2f}x"],
            ["Keras test accuracy", f"{training['test_accuracy'] * 100:.2f}% (10,000 images)"],
            ["Dynamic TFLite test accuracy", f"{dynamic['accuracy'] * 100:.2f}% (10,000 images)"],
            ["Edge speedup (cloud mean / edge mean)", f"{comparison['speedup']:.2f}x"],
            ["Upload per request", f"{cloud['payload_bytes']:,} bytes"],
            [
                "Equivalent upload at 30 FPS",
                f"{cloud['at_30_fps_kib_per_s']:.2f} KiB/s ({cloud['payload_bytes'] * 30 / 1000:.2f} kB/s)",
            ],
            [
                "Edge / cloud prediction",
                f"{edge['prediction']} / {cloud['prediction']} (match; true label 7)",
            ],
        ],
    )
    report.paragraph(
        "KiB means 1,024 bytes; kB means 1,000 bytes. The SavedModel ratio includes graph/export "
        "overhead; the Keras archive may additionally contain optimizer state. Neither ratio "
        "should be described as weight-only compression. FP32 TFLite is the cleaner "
        "like-for-like inference-format baseline."
    )
    report.table(
        ["Statistic", "Edge local", "Cloud total"],
        [
            [label, f(edge[key]), f(cloud[key])]
            for label, key in (
                ("Mean (ms)", "mean_ms"),
                ("Median (ms)", "median_ms"),
                ("p95 (ms)", "p95_ms"),
                ("Max (ms)", "max_ms"),
                ("Serial capacity (inferences/s)", "serial_throughput_per_s"),
            )
        ],
    )
    report.paragraph(
        f"Mean non-compute overhead was {cloud['mean_non_compute_ms']:.4f} ms. The JSON upload "
        f"was {cloud['payload_bytes'] / cloud['raw_float32_bytes']:.2f} times the 3,136-byte float32 "
        f"array, and {cloud['payload_bytes'] / 784:.2f} times the original 784-byte grayscale image. "
        f"The mean response body was {cloud['mean_response_body_bytes']:.1f} bytes. These are "
        "application-body sizes, excluding HTTP/TCP/IP headers, acknowledgments, retransmissions "
        "and TLS. Edge inference sends zero image bytes; model download/update traffic is a separate cost."
    )
    report.image(
        RESULTS / "latency_comparison.png",
        "Figure 1. Warm local, server-compute and HTTP-total latency.",
    )
    report.heading("6. Reflection questions")
    report.heading("R1 - Latency and real-time constraints", 2)
    report.paragraph(
        f"600 parts/minute = 10 parts/second, so one part arrives every 100 ms. "
        f"Edge mean {edge['mean_ms']:.4f} ms {'meets' if edge['mean_ms'] < 100 else 'misses'} that "
        f"budget; cloud mean {cloud['mean_ms']:.4f} ms "
        f"{'meets' if cloud['mean_ms'] < 100 else 'misses'} it in this localhost test. "
        f"At the stricter 10 ms threshold, edge mean "
        f"{'passes' if edge['mean_ms'] < 10 else 'fails'} and cloud mean "
        f"{'passes' if cloud['mean_ms'] < 10 else 'fails'}. Their p95 values are "
        f"{edge['p95_ms']:.4f} and {cloud['p95_ms']:.4f} ms respectively."
    )
    report.paragraph(
        "This does not certify either system for pedestrian detection: MNIST is much smaller "
        "than an automotive model, and camera capture, preprocessing, actuation, worst-case "
        "execution and missed detections are unmeasured. A safety-critical decision should not "
        "depend on an uncontrolled WAN or cloud availability. The local safety loop is the "
        "appropriate architecture; cloud services can support training and fleet analytics. "
        "A remote cloud usually adds WAN delay, but different hardware or batching could alter "
        "the compute comparison, so the measured speedup is not a universal lower bound."
    )
    report.heading("R2 - Privacy and data sovereignty", 2)
    report.table(
        ["Application / regulation", "Raw-data risk", "On-device design and residual duties"],
        [
            [
                "Home assistant audio in the EU; GDPR Article 25",
                "Continuous household conversations expose identity, private activity and bystanders.",
                "Detect the wake word locally; discard the rolling audio buffer and send only an intentional command. This implements minimization and privacy by default; lawful basis and retention controls still apply.",
            ],
            [
                "Bedside monitoring at a US HIPAA-covered hospital",
                "Patient images and signals can be identifiable protected health information.",
                "Compute an alarm locally; do not upload raw streams to a third party. This removes that raw-data disclosure path, not HIPAA duties for stored data, access controls or identifiable alerts.",
            ],
            [
                "Private-sector elder-care camera in Singapore; PDPA",
                "Room video reveals residents, visitors and sensitive daily routines; overseas storage adds transfer risks.",
                "Detect falls locally and send a minimal authorized alert, without raw video or identifying thumbnails. Consent, purpose limitation, protection and transfer obligations still apply where personal data is processed.",
            ],
        ],
    )
    report.paragraph(
        "The lab's cloud request contains the complete image pixels; local inference does not "
        "send them. In this experiment, however, loopback traffic stays on the same computer, "
        "so an actual cross-border disclosure was not performed. In a remote deployment, "
        "keeping raw data on-device eliminates that particular transmission/storage exposure "
        "only if telemetry, backups and logs also omit the raw data. It does not automatically "
        "eliminate all compliance exposure: labels may remain personal data, devices can be "
        "compromised, and encryption does not remove the cloud operator's processing role."
    )
    report.heading("R3 - Bandwidth economics", 2)
    report.paragraph(
        "Assumption: interpret the question's 50 KB as 50,000 bytes for every transmitted frame "
        "at 25 FPS. A keyframe-only size does not define a real H.264 stream's average bitrate "
        "without its GOP structure and inter-frame sizes; this is the requested simplified estimate."
    )
    report.table(
        ["Quantity", "Calculation", "Result (decimal units)"],
        [
            [
                "All-cloud uplink",
                "500 x 25 x 50,000 bytes/s",
                "625,000,000 B/s = 625 MB/s = 5 Gbit/s",
            ],
            ["Edge labels", "500 x 25 x 1 byte/s", "12,500 B/s = 12.5 kB/s = 0.1 Mbit/s"],
            ["Savings", "625,000,000 - 12,500", "624,987,500 B/s = 4.9999 Gbit/s"],
            ["Reduction", "(1 - 1/50,000) x 100", "99.998%; 50,000x smaller payload"],
            ["Daily cloud payload", "625,000,000 x 86,400", "54 TB/day"],
            ["Daily label payload", "12,500 x 86,400", "1.08 GB/day"],
        ],
    )
    report.paragraph(
        "If KB meant KiB, the cloud estimate would instead be 640 MB/s = 5.12 Gbit/s; label "
        "traffic is unchanged. Real packets also need timestamps, camera IDs and protocol "
        "headers, so 1-byte payloads do not imply 1-byte network packets. Batching labels "
        "reduces that overhead. The main gains are smaller backhaul links, less centralized "
        "ingestion/storage and more tolerance of limited connectivity. Costs do not fall by "
        "exactly the same percentage: edge hardware, updates, monitoring and occasional raw "
        "event uploads still cost money. Labels alone also lose forensic video detail."
    )
    report.paragraph(
        f"For the actual MNIST experiment, {cloud['payload_bytes']:,} bytes/request at 30 FPS "
        f"is {cloud['at_30_fps_kib_per_s']:.2f} KiB/s. This is measured JSON overhead, not an "
        "H.264 compression ratio; the two encodings should not be equated."
    )
    report.heading("R4 - Connectivity and resilience", 2)
    report.paragraph(
        "The automation started its own local server, confirmed a healthy response, ran the "
        "online measurements, and terminated that specific process. The ordinary cloud client "
        f"then exited with code {connectivity['cloud_without_fallback_exit_code']} and logged a "
        "connection failure. Without restarting the server, local inference succeeded and "
        f"predicted {connectivity['edge_without_server']['prediction']}. Logs are retained in "
        "results/cloud_unavailable.log and results/edge_offline.log."
    )
    report.paragraph(
        "Cloud inference requires a functioning client, network path and server; local "
        "inference removes the latter two dependencies for this task, but still requires "
        "power, a valid installed model and functioning hardware. Offline operation is "
        "non-negotiable in an air-gapped industrial control facility, on an underwater "
        "inspection robot where radio communication is infeasible, and on a deep-space "
        "probe where light-travel time prevents a timely remote control loop."
    )
    report.heading("R5 - Edge-cloud continuum", 2)
    report.paragraph(
        "The Module 1 tier-selection framework is applied as five questions, one for each of the "
        "four constraints plus a resource check: (1) Latency - what decision deadline applies? "
        "(2) Bandwidth - how much data must be transferred per decision? (3) Privacy - may "
        "identifiable raw data leave the device or jurisdiction? (4) Connectivity - must the "
        "decision work without a network? (5) Resources - what compute, storage and "
        "multi-device context does the model need?"
    )
    report.table(
        ["Scenario", "Five-question assessment", "Recommended tier / primary driver"],
        [
            [
                "(a) Always-on keyword spotting",
                "Immediate response; continuous audio; private conversations; must work offline; tiny model fits device.",
                "Edge / privacy. Connectivity and bandwidth reinforce the choice; intentional post-wake queries may use cloud.",
            ],
            [
                "(b) Monthly patient-outcome analysis",
                "Monthly deadline; large records; regulated patient data; scheduled connectivity is acceptable; benefits from aggregated compute.",
                "Cloud / privacy governs eligibility. Use an authorized compliant region, access controls and de-identification where appropriate. If raw identifiable records cannot leave the hospital, use hospital fog instead.",
            ],
            [
                "(c) Robot arm collision avoidance",
                "Very tight deadline; continuous sensors; plant-sensitive data; must work during disconnection; local model/control loop feasible.",
                "Edge / latency. A safety-rated local controller remains responsible; fog/cloud can monitor and retrain.",
            ],
            [
                "(d) Credit-card fraud at a terminal",
                "Transaction-time response; compact records; payment/identity data; intermittent WAN possible; cross-terminal patterns useful.",
                "Fog / latency, assuming a trusted nearby payment gateway serving multiple terminals. Edge provides a restricted offline risk check; cloud contributes global fraud intelligence and authorization.",
            ],
        ],
    )
    report.paragraph(
        "The tier choice depends on the stated assumptions, not just the application name. "
        "A terminal without a trusted fog gateway must use an edge/cloud combination. A "
        "local fraud score does not authorize an offline payment or replace issuer rules. "
        "Monthly analysis is not latency-critical, but being batch work does not override "
        "patient-data governance. Privacy is the dominant feasibility constraint there, "
        "while aggregation/compute motivates using cloud once that constraint is satisfied."
    )
    report.heading("7. Extensions for advanced students")
    report.heading("A - Full integer quantization", 2)
    report.table(
        ["Variant", "Size (KiB)", "Accuracy: first 1,000", "Mean latency: first 1,000 (ms)"],
        [
            [
                name,
                f"{r['bytes'] / 1024:.2f}",
                f"{r['first_1000_correct']}/1000 ({r['first_1000_accuracy'] * 100:.2f}%)",
                f(r["first_1000_latency"]["mean_ms"]),
            ]
            for name, r in [("Dynamic range", dynamic), ("Full integer", integer)]
        ],
    )
    difference = (integer["first_1000_accuracy"] - dynamic["first_1000_accuracy"]) * 100
    report.paragraph(
        f"Full-integer minus dynamic accuracy is {difference:+.2f} percentage points on the "
        f"same first 1,000 test images. The Keras reference on that subset is "
        f"{evaluation['first_1000_keras_accuracy'] * 100:.2f}%. The calibration generator uses "
        "training images only. Both inference paths include boundary conversion and output "
        "retrieval, not just interpreter.invoke(). The integer model is not assumed to be "
        "smaller or faster: extra boundary operators, kernel choice and small-model overhead "
        "can offset the benefit of integer arithmetic on this CPU."
    )
    report.heading("B - Four concurrent cloud requests", 2)
    report.table(
        ["Run", "Requests", "Mean / p95 (ms)", "Wall time (s)", "Throughput (requests/s)"],
        [
            [
                "Serial requests baseline",
                str(cloud["count"]),
                f"{cloud['mean_ms']:.3f} / {cloud['p95_ms']:.3f}",
                f"{cloud['wall_seconds']:.3f}",
                f"{cloud['wall_throughput_per_s']:.2f}",
            ],
            [
                "One async camera (control)",
                str(single["count"]),
                f"{single['mean_ms']:.3f} / {single['p95_ms']:.3f}",
                f"{single['wall_seconds']:.3f}",
                f"{single['wall_throughput_per_s']:.2f}",
            ],
            [
                "Four async cameras",
                str(four["count"]),
                f"{four['mean_ms']:.3f} / {four['p95_ms']:.3f}",
                f"{four['wall_seconds']:.3f}",
                f"{four['wall_throughput_per_s']:.2f}",
            ],
        ],
    )
    report.paragraph(
        f"Each camera issues 100 sequential requests; four coroutines run simultaneously after "
        f"ten warm-ups each. Concurrency is four outstanding requests at most, not a claim of "
        f"four simultaneous model invocations. Compared with the one-camera async control, "
        f"four-camera throughput changes by "
        f"{four['wall_throughput_per_s'] / single['wall_throughput_per_s']:.2f}x and mean "
        f"per-request latency by {four['mean_ms'] / single['mean_ms']:.2f}x. Predictions were "
        f"{four['predictions']}; the expected digit is 7."
    )
    report.paragraph(
        "The separate one-camera httpx control reduces the confounding effect of comparing "
        "two different client libraries. Total throughput is completed requests divided by "
        "wall-clock duration, not 1000 divided by mean per-request latency under concurrency. "
        "The single interpreter is serialized by a lock; adding clients does not add compute "
        "capacity. Scheduling, HTTP processing and queuing affect per-camera latency. A "
        "production service could use a bounded pool of interpreters or workers, batching "
        "and backpressure, at the cost of memory, coordination and sometimes additional delay. "
        "This small localhost run does not establish a general cloud scaling limit."
    )
    report.heading("C - FP32 versus dynamic-range INT8", 2)
    report.table(
        ["TFLite format", "Correct / 10,000", "Accuracy (%)", "Mean latency (ms)", "Size (KiB)"],
        [
            [
                name,
                str(r["correct"]),
                f"{r['accuracy'] * 100:.2f}",
                f(r["latency"]["mean_ms"]),
                f"{r['bytes'] / 1024:.2f}",
            ]
            for name, r in [
                ("FP32", fp32),
                ("Dynamic range", dynamic),
                ("Full integer (extra)", integer),
            ]
        ],
    )
    report.image(
        RESULTS / "model_comparison.png",
        "Figure 2. Accuracy, mean latency and file size; full official MNIST test set.",
    )
    report.paragraph(
        f"FP32-to-dynamic size reduction is {fp32['bytes'] / dynamic['bytes']:.2f}x; the measured "
        f"accuracy change is {(dynamic['accuracy'] - fp32['accuracy']) * 100:+.2f} percentage "
        "points. Dynamic-range INT8 is the required comparison here; full integer is included "
        "as an additional bar so the two quantization methods are not confused."
    )
    report.paragraph(
        "There is no universal acceptable quantization threshold. For a non-safety-critical "
        "digit demo, an illustrative pre-agreed rule could require at least 97% top-1 accuracy "
        "and at most 0.5 percentage-point loss relative to FP32. These are example acceptance "
        "criteria, not a grading rule or a threshold chosen to prove production suitability. "
        "A collision detector instead needs application-specific false-negative limits, "
        "class-wise recall and worst-case latency; even unchanged aggregate accuracy could "
        "hide unacceptable safety errors. A 0.1 percentage-point change here is only ten "
        "images, so small differences should not be overinterpreted."
    )
    report.heading("D - Retry with local fallback", 2)
    report.table(
        ["Test", "Observed path", "Prediction", "Elapsed time"],
        [
            [
                "Server available",
                connectivity["online"]["source"],
                str(connectivity["online"]["prediction"]),
                f"{connectivity['online']['total_ms']:.2f} ms total",
            ],
            [
                "Server stopped, no fallback",
                "Explicit connection error, exit 1",
                "None",
                "See cloud_unavailable.log",
            ],
            [
                "Server stopped, local only",
                "Offline TFLite inference",
                str(connectivity["edge_without_server"]["prediction"]),
                f"{connectivity['edge_without_server']['mean_ms']:.4f} ms warm mean",
            ],
            [
                "Server stopped, fallback enabled",
                connectivity["offline"]["source"],
                str(connectivity["offline"]["prediction"]),
                f"{connectivity['offline']['total_ms']:.2f} ms total (cold load included)",
            ],
        ],
    )
    report.paragraph(
        "The fallback uses two attempts and a configurable 0.25 s requests timeout in the failure "
        "experiment. ConnectionError and Timeout are logged and retried; only after these "
        "connectivity failures does it select the local model. HTTP errors, invalid responses "
        "and a mismatched model are not silently treated as offline success. Tests also inject "
        "a requests.Timeout to verify timeout routing separately from real connection refusal."
    )
    report.paragraph(
        "A requests timeout is a connect/read inactivity bound, not an overall wall-clock "
        "deadline. Health checks, inference requests and retries can each consume time. The "
        "real server-down test gets connection refusal, not a measured WAN timeout. The "
        "fallback imports TensorFlow and loads the model on demand, so its total delay is "
        "much larger than warm edge inference. This demonstrates availability, not a "
        "10 ms safety-grade failover. A real-time design would preload the local model and "
        "use an explicit end-to-end deadline or local-first decision path."
    )
    report.heading("8. Verification, evidence and limitations")
    report.paragraph(
        f"{test_count} automated tests passed without failures or skips. Coverage includes "
        "parameter count and dataset splits, quantization scaling/clipping, positive-latency "
        "statistics, model identities and dtypes, valid and invalid API input, 40 distinct "
        "images under four concurrent clients, retry/timeout behavior, offline fallback, "
        "and propagation of HTTP errors. Actual server-up/server-down tests are separate "
        "from mocks and are recorded in connectivity.json."
    )
    report.table(
        ["Requirement", "Implementation / measured evidence"],
        [
            ["Build", "build_model.py; results/training.json; training.log; mnist_model.keras"],
            ["Convert", "convert_to_tflite.py; results/conversion.json; all three .tflite files"],
            [
                "Deploy / compare",
                "local_inference.py; cloud_server.py; cloud_client.py; compare_results.py",
            ],
            ["Section 5", "results/comparison.json; latency_samples.csv; report tables"],
            [
                "Section 6 R1-R5",
                "Section 6 of this report, using measured latency and failure behavior",
            ],
            [
                "Extension A",
                "Full-integer conversion; first 1,000-image evaluation in evaluation.json",
            ],
            ["Extension B", "cloud_client.py --concurrent; concurrency.json and concurrency.log"],
            [
                "Extension C",
                "evaluate_models.py; evaluation.json; model_comparison.png; per-image NPZ evidence",
            ],
            ["Extension D", "cloud_client.py --fallback; connectivity.json; online/offline logs"],
            ["Validation", "tests/test_lab.py; results/tests.log and tests.xml"],
        ],
    )
    report.paragraph(
        "The reference machine is relatively powerful, not a resource-limited microcontroller. "
        "No energy, RAM profiling, WAN jitter or production traffic burst was measured. Full "
        "TensorFlow is installed for convenience on Windows, so this project's environment "
        "size is not the deployable TFLite runtime footprint. The interpreter emits an upstream "
        "deprecation warning in TensorFlow 2.20; LiteRT is the future runtime, while this lab "
        "pins the working TensorFlow API used by the supplied instructions."
    )
    report.paragraph(
        "The defensible conclusion is that local inference removes the per-image HTTP path "
        "and its raw-data transfer, while cloud/fog can provide aggregation and shared compute. "
        "Which tier is appropriate depends on the application's deadlines, data governance, "
        "connectivity and model requirements, rather than a claim that one tier is always best."
    )
    report.heading("9. Reproduction and references")
    report.paragraph(
        "From the project directory in PowerShell, use a Python 3.13 virtual environment, "
        "install requirements.txt, then run .\\.venv\\Scripts\\python.exe run_lab.py. "
        "The runner retrains, converts, measures, checks connectivity, tests and rebuilds this "
        "report. To reuse existing models, add --skip-training. To rebuild just the report "
        "from saved measurements, run make_report.py. Detailed manual commands are in README.md."
    )
    for text in [
        "[1] BITS Pilani WILP, Lab Experiment 1 - Foundations of Edge AI, supplied assignment handout and LAB-1-Instructions.txt. Primary source for the architecture, required measurements and questions.",
        "[2] Google AI Edge, LiteRT post-training quantization: https://ai.google.dev/edge/litert/models/post_training_quantization",
        "[3] Google AI Edge, full integer quantization: https://ai.google.dev/edge/litert/models/post_training_integer_quant",
        "[4] FastAPI documentation: https://fastapi.tiangolo.com/ ; Requests timeout semantics: https://requests.readthedocs.io/en/latest/user/quickstart/#timeouts",
        "[5] GDPR Article 25, data protection by design/default (text reproduction): https://gdpr-info.eu/art-25-gdpr/ . Official regulation: https://eur-lex.europa.eu/eli/reg/2016/679/oj",
        "[6] US HHS, Summary of the HIPAA Privacy Rule: https://www.hhs.gov/hipaa/for-professionals/privacy/laws-regulations/index.html",
        "[7] Singapore Personal Data Protection Commission, PDPA overview: https://www.pdpc.gov.sg/about/the-legislation/pdpa-overview",
        "[8] MNIST as distributed by tf.keras.datasets.mnist: https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data",
    ]:
        report.paragraph(text)
    report.paragraph(
        "Declaration: All measurements were obtained by running the included programs on my computer, and the "
        "analysis was reviewed by me. - Arthika G (2025ab05180)"
    )
    report.save()

    included = [
        *ROOT.glob("*.py"),
        ROOT / "requirements.txt",
        ROOT / "requirements-lock.txt",
        ROOT / "pyproject.toml",
        ROOT / "README.md",
        ROOT / ".gitignore",
        *ROOT.glob("model*.tflite"),
        ROOT / "mnist_model.keras",
        ROOT / "test_sample.npy",
        ROOT / "test_data.npz",
        ROOT / "calibration_images.npy",
        *[p for p in (ROOT / "mnist_model").rglob("*") if p.is_file()],
        *[p for p in (ROOT / "tests").glob("*.py") if p.is_file()],
        *[
            p
            for p in RESULTS.iterdir()
            if p.is_file() and p.name not in {"manifest.json", "make_report.log"}
        ],
        *SUBMISSION.glob("Lab_1_Report.*"),
        *SUBMISSION.glob("Lab_Experiment_1_Foundations_of_EdgeAI_*.docx"),
    ]
    if any(not p.is_file() for p in included):
        raise FileNotFoundError(
            "A required packaging input is missing; check README and dependency lock"
        )
    save_json(
        "manifest.json",
        {
            "python": platform.python_version(),
            "files": {str(p.relative_to(ROOT)): digest(p) for p in sorted(included)},
        },
    )
    with ZipFile(SUBMISSION / "Lab_1_Submission.zip", "w", ZIP_DEFLATED) as archive:
        for path in [*included, RESULTS / "manifest.json"]:
            archive.write(path, path.relative_to(ROOT))
    print("Created editable Word report, PDF, Markdown, charts, raw evidence and submission ZIP.")


if __name__ == "__main__":
    main()
