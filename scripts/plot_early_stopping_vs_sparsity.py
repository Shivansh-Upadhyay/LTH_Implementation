
import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
IMP_DIR = RESULTS_DIR / "imp_full"
EVALUATIONS_FILE = IMP_DIR / "evaluations.csv"
OUTPUT_DIR = RESULTS_DIR / "analysis" / "lth" / "tables"
FIGURES_DIR = RESULTS_DIR / "analysis" / "lth" / "figures"

TOTAL_WEIGHTS = 266_200
NUMBER_OF_ROUNDS = 19


def load_best_iterations(path):
    best = {}

    with path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        required = {"round", "iteration", "validation_loss"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Missing required columns: {sorted(required)}"
            )

        for row in reader:
            round_number = int(row["round"])
            iteration = int(row["iteration"])
            validation_loss = float(row["validation_loss"])

            if round_number not in best or (
                validation_loss < best[round_number]["validation_loss"]
            ):
                best[round_number] = {
                    "iteration": iteration,
                    "validation_loss": validation_loss,
                }

    return best


def count_active_weights(mask_path):
    active_count = 0
    total_count = 0

    with mask_path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        required = {"layer", "weight_index", "active"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Unexpected mask CSV schema in {mask_path}"
            )

        for row in reader:
            active = int(row["active"])
            if active not in (0, 1):
                raise ValueError(f"Invalid mask value: {active}")

            total_count += 1
            active_count += active

    if total_count != TOTAL_WEIGHTS:
        raise ValueError(
            f"{mask_path}: expected {TOTAL_WEIGHTS} weights, "
            f"found {total_count}"
        )

    return active_count


def main():
    if not EVALUATIONS_FILE.exists():
        raise FileNotFoundError(EVALUATIONS_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    best_iterations = load_best_iterations(EVALUATIONS_FILE)

    rows = []

    for round_number in range(NUMBER_OF_ROUNDS):
        if round_number not in best_iterations:
            raise ValueError(
                f"No validation records for round {round_number}"
            )

        mask_path = (
            IMP_DIR
            / f"round_{round_number:02d}"
            / "masks.csv"
        )

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        active_count = count_active_weights(mask_path)
        remaining_percent = 100.0 * active_count / TOTAL_WEIGHTS

        rows.append({
            "round": round_number,
            "best_iteration": best_iterations[round_number]["iteration"],
            "best_validation_loss": best_iterations[round_number]["validation_loss"],
            "active_weights": active_count,
            "weights_remaining_percent": remaining_percent,
        })

    rows.sort(key=lambda row: row["weights_remaining_percent"])

    csv_output = OUTPUT_DIR / "early_stopping_vs_sparsity.csv"
    with csv_output.open("w", newline="") as csv_file:
        fieldnames = [
            "round",
            "best_iteration",
            "best_validation_loss",
            "active_weights",
            "weights_remaining_percent",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_output = FIGURES_DIR / "early_stopping_vs_sparsity.png"

    x = [row["weights_remaining_percent"] for row in rows]
    y = [row["best_iteration"] for row in rows]

    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker="o")
    plt.title("Early-Stopping Iteration vs. Weights Remaining")
    plt.xlabel("Weights remaining (%)")
    plt.ylabel("Iteration of minimum validation loss")
    plt.xlim(0, 105)
    plt.ylim(bottom=0)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_output, dpi=150)
    plt.close()

    print(f"Plot written: {plot_output}")
    print(f"Data written: {csv_output}")
    print(f"Rounds analyzed: {len(rows)}")

    for row in sorted(rows, key=lambda item: item["round"]):
        print(
            f"Round {row['round']:02d}: "
            f"{row['weights_remaining_percent']:.3f}% remaining, "
            f"early stopping at iteration {row['best_iteration']}"
        )


if __name__ == "__main__":
    main()
