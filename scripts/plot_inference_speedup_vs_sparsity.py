
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/analysis/inference/latency/tables/inference_repeatability_summary.csv"
OUTPUT = ROOT / "results/analysis/inference/latency/figures/speedup_vs_sparsity.png"

SPARSITY = {
    7: 78.93,
    12: 93.05,
    18: 98.15,
}

BATCH_SIZES = [1, 8, 32, 64, 256]
FRAMEWORKS = ["C++", "PyTorch"]

with INPUT.open(newline="") as f:
    rows = list(csv.DictReader(f))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)

for ax, framework in zip(axes, FRAMEWORKS):
    for batch in BATCH_SIZES:
        selected = [
            r for r in rows
            if r["framework"] == framework
            and int(r["batch_size"]) == batch
        ]

        selected.sort(key=lambda r: int(r["round"]))

        x = [SPARSITY[int(r["round"])] for r in selected]
        y = [float(r["mean_paired_speedup"]) for r in selected]

        ax.plot(
            x,
            y,
            marker="o",
            linewidth=2,
            markersize=6,
            label=f"Batch {batch}",
        )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.2,
        color="black",
        label="Dense = CSR",
    )

    ax.set_title(framework, fontsize=13)
    ax.set_xlabel("Sparsity (%)")
    ax.set_xlim(77, 99)
    ax.set_xticks([78.93, 93.05, 98.15])
    ax.set_xticklabels(["78.93", "93.05", "98.15"])
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

axes[0].set_ylabel("Dense / CSR speedup (×)")

fig.suptitle(
    "CSR Inference Speedup vs. Network Sparsity",
    fontsize=15,
)

fig.tight_layout()
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Plot saved: {OUTPUT}")
