
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMP_DIR = PROJECT_ROOT / "results" / "imp_full"
OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis" / "lth" / "tables"

TOTAL_WEIGHTS = 266_200

LAYER_TOTALS = {
    0: 235_200,
    1: 30_000,
    2: 1_000,
}


def load_best_evaluations(path):
    best = {}

    with path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        required = {
            "round",
            "iteration",
            "validation_loss",
            "validation_accuracy",
            "test_accuracy",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Unexpected evaluations.csv schema")

        for row in reader:
            round_number = int(row["round"])

            candidate = {
                "best_iteration": int(row["iteration"]),
                "best_validation_loss": float(row["validation_loss"]),
                "best_validation_accuracy": float(
                    row["validation_accuracy"]
                ),
                "test_accuracy_at_best": float(row["test_accuracy"]),
            }

            if (
                round_number not in best
                or candidate["best_validation_loss"]
                < best[round_number]["best_validation_loss"]
            ):
                best[round_number] = candidate

    return best


def load_layer_counts(mask_path):
    counts = {layer: 0 for layer in LAYER_TOTALS}
    totals = {layer: 0 for layer in LAYER_TOTALS}
    seen = {layer: set() for layer in LAYER_TOTALS}

    with mask_path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        required = {"layer", "weight_index", "active"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected mask schema: {mask_path}")

        for row in reader:
            layer = int(row["layer"])
            index = int(row["weight_index"])
            active = int(row["active"])

            if layer not in LAYER_TOTALS:
                raise ValueError(f"Unexpected layer: {layer}")

            if index in seen[layer]:
                raise ValueError(
                    f"Duplicate index {index} in layer {layer}"
                )

            if active not in (0, 1):
                raise ValueError(f"Invalid mask value: {active}")

            seen[layer].add(index)
            totals[layer] += 1
            counts[layer] += active

    for layer, expected in LAYER_TOTALS.items():
        if totals[layer] != expected:
            raise ValueError(
                f"{mask_path}, layer {layer}: expected {expected}, "
                f"found {totals[layer]}"
            )

    return counts


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    evaluations = load_best_evaluations(
        IMP_DIR / "evaluations.csv"
    )

    rows = []

    for round_number in range(19):
        if round_number not in evaluations:
            raise ValueError(f"Missing evaluation for round {round_number}")

        mask_path = (
            IMP_DIR
            / f"round_{round_number:02d}"
            / "masks.csv"
        )

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        layer_counts = load_layer_counts(mask_path)
        active_total = sum(layer_counts.values())

        remaining_percent = 100.0 * active_total / TOTAL_WEIGHTS
        sparsity_percent = 100.0 - remaining_percent

        row = {
            "round": round_number,
            "total_weights": TOTAL_WEIGHTS,
            "active_weights": active_total,
            "weights_remaining_percent": remaining_percent,
            "sparsity_percent": sparsity_percent,
            "layer_0_active": layer_counts[0],
            "layer_1_active": layer_counts[1],
            "layer_2_active": layer_counts[2],
            **evaluations[round_number],
        }

        rows.append(row)

    csv_path = OUTPUT_DIR / "consolidated_round_results.csv"

    fieldnames = list(rows[0].keys())

    with csv_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    markdown_path = OUTPUT_DIR / "consolidated_round_results.md"

    display_columns = [
        ("round", "Round"),
        ("active_weights", "Active weights"),
        ("weights_remaining_percent", "Remaining (%)"),
        ("sparsity_percent", "Sparsity (%)"),
        ("layer_0_active", "Layer 0 active"),
        ("layer_1_active", "Layer 1 active"),
        ("layer_2_active", "Output active"),
        ("best_iteration", "Best iteration"),
        ("best_validation_loss", "Best val. loss"),
        ("best_validation_accuracy", "Val. accuracy"),
        ("test_accuracy_at_best", "Test accuracy"),
    ]

    with markdown_path.open("w") as md_file:
        md_file.write("# Consolidated IMP Results\n\n")
        md_file.write(
            "Test accuracy is measured at the checkpoint selected "
            "by minimum validation loss. Percentages are shown as "
            "percent, not fractions.\n\n"
        )

        md_file.write(
            "| " + " | ".join(label for _, label in display_columns)
            + " |\n"
        )
        md_file.write(
            "| " + " | ".join("---" for _ in display_columns)
            + " |\n"
        )

        for row in rows:
            values = []

            for key, _ in display_columns:
                value = row[key]

                if key in {
                    "weights_remaining_percent",
                    "sparsity_percent",
                }:
                    values.append(f"{value:.3f}")
                elif key in {
                    "best_validation_loss",
                }:
                    values.append(f"{value:.6f}")
                elif key in {
                    "best_validation_accuracy",
                    "test_accuracy_at_best",
                }:
                    values.append(f"{100.0 * value:.2f}%")
                else:
                    values.append(str(value))

            md_file.write("| " + " | ".join(values) + " |\n")

    print(f"CSV written: {csv_path}")
    print(f"Markdown table written: {markdown_path}")
    print(f"Rounds included: {len(rows)}")
    print(f"Round 18 active weights: {rows[-1]['active_weights']}")
    print(
        "Round 18 weights remaining: "
        f"{rows[-1]['weights_remaining_percent']:.3f}%"
    )


if __name__ == "__main__":
    main()
