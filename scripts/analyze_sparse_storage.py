
import csv
from pathlib import Path

INPUT = Path("results/analysis/lth/tables/consolidated_round_results.csv")
OUTPUT = Path("results/analysis/inference/storage/tables/storage_comparison.csv")

# CSR dimensions are transposed relative to the original dense weights:
# rows = output neurons, columns = input neurons.
LAYERS = [
    ("layer_0", 300, 784),
    ("layer_1", 100, 300),
    ("layer_2", 10, 100),
]


def csr_storage_bytes(active_weights, rows):
    values_bytes = 4 * active_weights
    column_index_bytes = 4 * active_weights
    row_pointer_bytes = 4 * (rows + 1)

    return values_bytes + column_index_bytes + row_pointer_bytes


def main():
    with INPUT.open("r", newline="") as file:
        reader = csv.DictReader(file)

        required = {
            "round",
            "total_weights",
            "active_weights",
            *(f"{name}_active" for name, _, _ in LAYERS),
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV is missing required columns")

        results = []

        for record in reader:
            round_number = int(record["round"])

            total_dense = 0
            total_csr = 0

            row = {"round": round_number}

            for name, rows, cols in LAYERS:
                active = int(record[f"{name}_active"])
                dense_bytes = 4 * rows * cols
                csr_bytes = csr_storage_bytes(active, rows)

                saving_percent = (
                    100.0 * (dense_bytes - csr_bytes) / dense_bytes
                )

                row[f"{name}_active"] = active
                row[f"{name}_dense_bytes"] = dense_bytes
                row[f"{name}_csr_bytes"] = csr_bytes
                row[f"{name}_saving_percent"] = saving_percent

                total_dense += dense_bytes
                total_csr += csr_bytes

            row["total_dense_bytes"] = total_dense
            row["total_csr_bytes"] = total_csr
            row["total_saving_percent"] = (
                100.0 * (total_dense - total_csr) / total_dense
            )

            results.append(row)

    if len(results) != 19:
        raise ValueError(
            f"Expected 19 pruning rounds, found {len(results)}"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"Processed {len(results)} pruning rounds.")
    print(f"Saved: {OUTPUT}")
    print()
    print(
        f"{'Round':>5} {'Sparsity':>10} "
        f"{'Dense KB':>12} {'CSR KB':>12} {'Saving':>10}"
    )

    for result in results:
        dense_kb = result["total_dense_bytes"] / 1024
        csr_kb = result["total_csr_bytes"] / 1024

        print(
            f"{result['round']:5d} "
            f"{100.0 * (1 - (
                sum(result[f'{name}_active'] for name, _, _ in LAYERS)
                / 266200
            )):9.2f}% "
            f"{dense_kb:12.2f} "
            f"{csr_kb:12.2f} "
            f"{result['total_saving_percent']:9.2f}%"
        )


if __name__ == "__main__":
    main()
