
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

CSV_PATH = Path("results/analysis/inference/latency/tables/combined_inference_repeatability.csv")
OUTPUT_PATH = Path("results/analysis/inference/latency/figures/speedup_repeatability_cv.png")

ROUNDS = [7, 12, 18]
SPARSITY = {7: 78.93, 12: 93.05, 18: 98.15}
BATCH_SIZES = [1, 8, 32, 64, 256]
FRAMEWORKS = ["C++", "PyTorch"]

# Load measurements.
with CSV_PATH.open(newline="") as f:
    rows = list(csv.DictReader(f))

# Pair Dense and CSR measurements within each independent run.
measurements = {}

for row in rows:
    key = (
        row["framework"],
        int(row["run"]),
        int(row["round"]),
        int(row["batch_size"]),
    )

    implementation = row["implementation"].upper()

    measurements.setdefault(key, {})[implementation] = float(
        row["median_latency_us"]
    )

# Calculate paired speedups and group them across independent runs.
speedups = defaultdict(list)

for (framework, run, round_num, batch_size), values in measurements.items():
    if set(values) != {"DENSE", "CSR"}:
        raise ValueError(
            f"Incomplete Dense/CSR pair: "
            f"{framework}, run {run}, round {round_num}, batch {batch_size}"
        )

    speedup = values["DENSE"] / values["CSR"]
    speedups[(framework, round_num, batch_size)].append(speedup)

# Calculate coefficient of variation for each condition.
cv_values = {}

for key, values in speedups.items():
    if len(values) != 3:
        raise ValueError(f"Expected 3 runs for {key}, found {len(values)}")

    mean_speedup = statistics.mean(values)
    sd_speedup = statistics.stdev(values)

    cv_values[key] = (
        sd_speedup / mean_speedup * 100
        if mean_speedup != 0
        else 0
    )

# Plot.
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

for ax, framework in zip(axes, FRAMEWORKS):
    for batch_size in BATCH_SIZES:
        cvs = [
            cv_values[(framework, round_num, batch_size)]
            for round_num in ROUNDS
        ]

        ax.plot(
            [SPARSITY[r] for r in ROUNDS],
            cvs,
            marker="o",
            linewidth=2,
            label=f"Batch {batch_size}",
        )

    ax.set_title(framework)
    ax.set_xlabel("Network sparsity (%)")
    ax.set_xticks([SPARSITY[r] for r in ROUNDS])
    ax.grid(True, alpha=0.3)
    ax.legend()

max_cv = max(cv_values.values())

for ax in axes:
    ax.set_ylim(0, max_cv * 1.15)

axes[0].set_ylabel("Speedup coefficient of variation (%)")

fig.suptitle(
    "Repeatability of CSR Inference Speedup",
    fontsize=15,
)
fig.tight_layout(rect=[0, 0, 1, 0.94])

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")

print(f"Saved plot to: {OUTPUT_PATH}")
plt.show()
