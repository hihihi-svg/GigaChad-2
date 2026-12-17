
from pathlib import Path
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "results" / "reports"
GRAPHS = ROOT / "results" / "graphs"

REPORTS.mkdir(parents=True, exist_ok=True)
GRAPHS.mkdir(parents=True, exist_ok=True)

INPUT = REPORTS / "realtime_comparison_detailed.csv"

# Required audio formats
FORMATS = [
    (16000.0, "f32"),
    (16000.0, "i16"),
    (16000.0, "i8"),
    (8000.0, "i16"),
    (8000.0, "i8"),
]

FORMAT_LABELS = {
    (16000.0, "f32"): "16 kHz float32",
    (16000.0, "i16"): "16 kHz int16",
    (16000.0, "i8"): "16 kHz int8",
    (8000.0, "i16"): "8 kHz int16",
    (8000.0, "i8"): "8 kHz int8",
}

# --------------------------------------------------
# Read experiment results and calculate performance
# --------------------------------------------------

groups = defaultdict(list)
all_rows = []

def number(row, field, default=0.0):
    value = row.get(field, "")
    if value is None or str(value).strip() == "":
        return default
    return float(value)


with INPUT.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):

        send = number(row, "send_seconds")
        audio = number(row, "audio_seconds")
        fs = number(row, "sample_rate")

        if send <= 0 or audio <= 0:
            print("Skipping invalid measurement:", row)
            continue

        # Actual achieved speed relative to real time.
        speed_factor = audio / send

        # Allow 5% timing margin.
        near_realtime = send <= audio * 1.05

        expected_samples = round(fs * audio)
        received_samples = number(row, "samples_received", -1)

        error_fields = [
            "bad_crc",
            "bad_len",
            "seq_gaps",
            "duplicates",
            "uart_errors"
        ]

        errors = sum(
            number(row, field)
            for field in error_fields
        )

        integrity_pass = (
            errors == 0
            and received_samples == expected_samples
        )

        row["speed_factor"] = speed_factor
        row["near_realtime"] = near_realtime
        row["integrity_pass"] = integrity_pass

        all_rows.append(row)

        key = (
            row["interface"],
            number(row, "baud_setting"),
            fs,
            row["format"]
        )

        groups[key].append(row)


if not all_rows:
    raise RuntimeError("No valid experiment results found.")


# --------------------------------------------------
# Build grouped summary
# --------------------------------------------------

summary = []

for key, rows in groups.items():

    throughputs = [
        number(r, "throughput_Bps") for r in rows
    ]

    durations = [
        number(r, "send_seconds") for r in rows
    ]

    speeds = [
        r["speed_factor"] for r in rows
    ]

    summary.append({
        "interface": key[0],
        "baud_setting": key[1],
        "sample_rate": key[2],
        "format": key[3],
        "tests": len(rows),

        "average_throughput_Bps": round(
            np.mean(throughputs), 2
        ),

        "minimum_throughput_Bps": round(
            min(throughputs), 2
        ),

        "maximum_throughput_Bps": round(
            max(throughputs), 2
        ),

        "average_speed_factor": round(
            np.mean(speeds), 4
        ),

        "maximum_send_seconds": round(
            max(durations), 4
        ),

        "near_realtime_passes": sum(
            r["near_realtime"] for r in rows
        ),

        "integrity_passes": sum(
            r["integrity_pass"] for r in rows
        )
    })


# --------------------------------------------------
# Save grouped summary CSV
# --------------------------------------------------

summary_path = REPORTS / "near_realtime_summary.csv"

with summary_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(summary[0].keys())
    )
    writer.writeheader()
    writer.writerows(summary)


# --------------------------------------------------
# Graph 1: Throughput against audio format
# --------------------------------------------------

interfaces = [
    ("Native USB", 115200.0),
    ("UART", 115200.0),
    ("UART", 921600.0),
    ("UART", 2000000.0),
]

interface_labels = [
    "Native USB",
    "UART 115200",
    "UART 921600",
    "UART 2000000",
]

values = []

for interface, baud in interfaces:

    interface_values = []

    for fs, fmt in FORMATS:

        matching = [
            row for row in summary
            if row["interface"] == interface
            and row["baud_setting"] == baud
            and row["sample_rate"] == fs
            and row["format"] == fmt
        ]

        if matching:
            interface_values.append(
                matching[0]["average_throughput_Bps"]
            )
        else:
            interface_values.append(np.nan)

    values.append(interface_values)


x = np.arange(len(FORMATS))
width = 0.2

fig, ax = plt.subplots(figsize=(13, 6))

for i, label in enumerate(interface_labels):

    ax.bar(
        x + (i - 1.5) * width,
        values[i],
        width,
        label=label
    )

ax.set_xlabel("Audio format")
ax.set_ylabel("Average payload throughput (bytes/second)")
ax.set_title("Real-Time Audio Transfer Throughput Comparison")

ax.set_xticks(x)
ax.set_xticklabels([
    FORMAT_LABELS[item] for item in FORMATS
])

ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

throughput_path = GRAPHS / "realtime_throughput_comparison.png"
fig.savefig(throughput_path, dpi=300)
plt.close(fig)


# --------------------------------------------------
# Graph 2: Achieved speed against UART baud rate
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# UART: actual baud-rate comparison
ax = axes[0]

for fs, fmt in FORMATS:

    points = [
        row for row in summary
        if row["interface"] == "UART"
        and row["sample_rate"] == fs
        and row["format"] == fmt
    ]

    points.sort(key=lambda r: r["baud_setting"])

    if points:
        ax.plot(
            [r["baud_setting"] for r in points],
            [r["average_speed_factor"] for r in points],
            marker="o",
            label=FORMAT_LABELS[(fs, fmt)]
        )

ax.set_xlabel("UART baud rate (bits/second)")
ax.set_ylabel("Achieved speed (× real time)")
ax.set_title("UART: Speed vs Baud Rate")
ax.set_xscale("log")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)


# Native USB: baud-independent connection
ax = axes[1]

for fs, fmt in FORMATS:

    points = [
        row for row in summary
        if row["interface"] == "Native USB"
        and row["sample_rate"] == fs
        and row["format"] == fmt
    ]

    if points:
        ax.scatter(
            ["Native USB"],
            [points[0]["average_speed_factor"]],
            label=FORMAT_LABELS[(fs, fmt)],
            s=55
        )

ax.set_xlabel("USB CDC interface (baud-independent)")
ax.set_ylabel("Achieved speed (× real time)")
ax.set_title("Native USB: Achieved Speed")
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8)

fig.tight_layout()

speed_path = GRAPHS / "speed_vs_baud.png"
fig.savefig(speed_path, dpi=300)
plt.close(fig)


# --------------------------------------------------
# Print final summary
# --------------------------------------------------

print("\nMISSION 1 NEAR-REAL-TIME ANALYSIS")
print("--------------------------------")

print("Total tests:", sum(r["tests"] for r in summary))

print(
    "Near-real-time passes:",
    sum(r["near_realtime_passes"] for r in summary)
)

print(
    "Integrity passes:",
    sum(r["integrity_passes"] for r in summary)
)

print("\nGrouped configurations:", len(summary))

print("\nSaved files:")
print(summary_path)
print(throughput_path)
print(speed_path)
