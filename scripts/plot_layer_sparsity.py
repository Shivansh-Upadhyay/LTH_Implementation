
import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMP_DIR = PROJECT_ROOT / "results" / "imp_full"
OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "lth" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "analysis" / "lth" / "figures"

NUMBER_OF_ROUNDS = 19

LAYER_INFO = {
    0: ("Input → Hidden 1", 235_200),
    1: ("Hidden 1 → Hidden 2", 30_000),
    2: ("Hidden 2 → Output", 1_000),
}


def load_layer_counts(mask_path):
    counts = {layer: 0 for layer in LAYER_INFO}
    totals = {layer: 0 for layer in LAYER_INFO}

    with mask_path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        required = {"layer", "weight_index", "active"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected CSV schema: {mask_path}")

        seen_indices = {layer: set() for layer in LAYER_INFO}

        for row in reader:
            layer = int(row["layer"])
            index = int(row["weight_index"])
            active = int(row["active"])

            if layer not in LAYER_INFO:
                raise ValueError(f"Unexpected layer {layer}")

            if active not in (0, 1):
                raise ValueError(f"Invalid mask value {active}")

            if index in seen_indices[layer]:
                raise ValueError(
                    f"Duplicate weight index {index} in layer {layer}"
                )

            seen_indices[layer].add(index)
            totals[layer] += 1
            counts[layer] += active

    for layer, (_, expected_total) in LAYER_INFO.items():
        if totals[layer] != expected_total:
            raise ValueError(
                f"{mask_path}, layer {layer}: expected "
                f"{expected_total} weights, found {totals[layer]}"
            )

    return counts


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for round_number in range(NUMBER_OF_ROUNDS):
        mask_path = (
            IMP_DIR
            / f"round_{round_number:02d}"
            / "masks.csv"
        )

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        active_counts = load_layer_counts(mask_path)

        for layer, (layer_name, total) in LAYER_INFO.items():
            active = active_counts[layer]
            sparsity = 100.0 * (1.0 - active / total)

            rows.append({
                "round": round_number,
                "layer": layer,
                "layer_name": layer_name,
                "total_weights": total,
                "active_weights": active,
                "sparsity_percent": sparsity,
            })

    csv_output = OUTPUT_DIR / "layer_sparsity.csv"

    with csv_output.open("w", newline="") as csv_file:
        fieldnames = [
            "round",
            "layer",
            "layer_name",
            "total_weights",
            "active_weights",
            "sparsity_percent",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_output = FIGURES_DIR / "layer_sparsity_vs_round.png"

    plt.figure(figsize=(10, 6))

    for layer, (layer_name, _) in LAYER_INFO.items():
        layer_rows = [
            row for row in rows if row["layer"] == layer
        ]

        rounds = [row["round"] for row in layer_rows]
        sparsities = [
            row["sparsity_percent"] for row in layer_rows
        ]

        plt.plot(
            rounds,
            sparsities,
            marker="o",
            label=layer_name,
        )

    plt.title("Per-Layer Sparsity Across IMP Rounds")
    plt.xlabel("Pruning round")
    plt.ylabel("Sparsity (%)")
    plt.xticks(range(NUMBER_OF_ROUNDS))
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_output, dpi=150)
    plt.close()

    print(f"Plot written: {plot_output}")
    print(f"Data written: {csv_output}")
    print(f"Rounds analyzed: {NUMBER_OF_ROUNDS}")

    print("\nFinal per-layer sparsity:")
    for layer, (layer_name, _) in LAYER_INFO.items():
        final_row = next(
            row for row in rows
            if row["round"] == NUMBER_OF_ROUNDS - 1
            and row["layer"] == layer
        )
        print(
            f"{layer_name}: "
            f"{final_row['sparsity_percent']:.3f}% "
            f"({final_row['active_weights']} active weights)"
        )


if __name__ == "__main__":
    main()
