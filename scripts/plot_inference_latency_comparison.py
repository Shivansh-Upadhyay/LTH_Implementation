
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = Path("results/analysis/inference/latency/tables/inference_repeatability_summary.csv")
OUTPUT_PATH = Path("results/analysis/inference/latency/figures/latency_comparison.png")

# Load the summary data.
rows = []
with CSV_PATH.open(newline="") as f:
    rows = list(csv.DictReader(f))

frameworks = ["C++", "PyTorch"]
rounds = [7, 12, 18]
batch_sizes = [1, 8, 32, 64, 256]

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9),
    sharey="row",
)

x = np.arange(len(batch_sizes))
width = 0.36

for row_idx, framework in enumerate(frameworks):
    for col_idx, round_num in enumerate(rounds):
        ax = axes[row_idx, col_idx]

        subset = [
            r for r in rows
            if r["framework"] == framework
            and int(r["round"]) == round_num
        ]
        subset.sort(key=lambda r: int(r["batch_size"]))

        if len(subset) != len(batch_sizes):
            raise ValueError(
                f"Expected {len(batch_sizes)} rows for "
                f"{framework}, round {round_num}; found {len(subset)}"
            )

        dense = [float(r["dense_mean_us"]) for r in subset]
        dense_sd = [float(r["dense_sd_us"]) for r in subset]
        csr = [float(r["csr_mean_us"]) for r in subset]
        csr_sd = [float(r["csr_sd_us"]) for r in subset]

        ax.bar(
            x - width / 2,
            dense,
            width,
            yerr=dense_sd,
            capsize=3,
            label="Dense",
        )
        ax.bar(
            x + width / 2,
            csr,
            width,
            yerr=csr_sd,
            capsize=3,
            label="CSR",
        )

        ax.set_title(f"Round {round_num}")
        ax.set_xticks(x)
        ax.set_xticklabels(batch_sizes)
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3, which="both")
        ax.set_axisbelow(True)

        if row_idx == 1:
            ax.set_xlabel("Batch size")

        if col_idx == 0:
            ax.set_ylabel(f"{framework}\nLatency (µs)")

        if row_idx == 0 and col_idx == 0:
            ax.legend()

fig.suptitle(
    "Dense vs. CSR Inference Latency",
    fontsize=16,
)
fig.tight_layout(rect=[0, 0, 1, 0.96])

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
print(f"Saved plot to: {OUTPUT_PATH}")

plt.show()
