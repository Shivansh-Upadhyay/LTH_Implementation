
import csv
from pathlib import Path

import matplotlib.pyplot as plt

INPUT = Path("results/analysis/inference/storage/tables/storage_comparison.csv")
OUTPUT = Path("results/analysis/inference/storage/figures/storage_vs_sparsity.png")

TOTAL_WEIGHTS = 266200
LAYER_COLUMNS = [
    "layer_0_active",
    "layer_1_active",
    "layer_2_active",
]

sparsities = []
dense_kb = []
csr_kb = []
rounds = []

with INPUT.open("r", newline="") as file:
    reader = csv.DictReader(file)

    for record in reader:
        active = sum(int(record[column]) for column in LAYER_COLUMNS)

        rounds.append(int(record["round"]))
        sparsities.append(100.0 * (1.0 - active / TOTAL_WEIGHTS))
        dense_kb.append(int(record["total_dense_bytes"]) / 1024)
        csr_kb.append(int(record["total_csr_bytes"]) / 1024)

# Find the first round where CSR storage is smaller than dense storage.
break_even_index = next(
    i for i, (dense, csr) in enumerate(zip(dense_kb, csr_kb))
    if csr < dense
)

break_even_sparsity = sparsities[break_even_index]

plt.figure(figsize=(9, 5.5))

plt.plot(
    sparsities,
    dense_kb,
    marker="o",
    label="Dense FP32",
)

plt.plot(
    sparsities,
    csr_kb,
    marker="s",
    label="CSR FP32",
)

plt.axvline(
    break_even_sparsity,
    linestyle="--",
    label=f"CSR break-even: {break_even_sparsity:.2f}%",
)

plt.annotate(
    f"Round {rounds[break_even_index]}\n"
    f"{break_even_sparsity:.2f}% sparsity",
    xy=(
        break_even_sparsity,
        csr_kb[break_even_index],
    ),
    xytext=(break_even_sparsity + 5, dense_kb[0] * 0.72),
    arrowprops={"arrowstyle": "->"},
)

plt.xlabel("Unstructured weight sparsity (%)")
plt.ylabel("Weight storage (KiB)")
plt.title("Dense vs CSR Storage Across IMP Pruning Rounds")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")

print(f"Saved: {OUTPUT}")
print(f"First CSR break-even: round {rounds[break_even_index]}")
print(f"Break-even sparsity: {break_even_sparsity:.2f}%")

plt.show()
