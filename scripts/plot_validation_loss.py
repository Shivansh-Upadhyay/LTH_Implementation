
import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATIONS_FILE = PROJECT_ROOT / "results" / "imp_full" / "evaluations.csv"
OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "analysis"
    / "lth"
    / "figures"
    / "validation_loss_vs_iteration.png"
)

SELECTED_ROUNDS = [0, 7, 18]


def load_round_data(path):
    round_data = {round_number: [] for round_number in SELECTED_ROUNDS}

    with path.open("r", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        required_columns = {"round", "iteration", "validation_loss"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                f"CSV must contain these columns: {sorted(required_columns)}"
            )

        for row in reader:
            round_number = int(row["round"])

            if round_number not in round_data:
                continue

            iteration = int(row["iteration"])
            validation_loss = float(row["validation_loss"])

            round_data[round_number].append(
                (iteration, validation_loss)
            )

    for round_number, records in round_data.items():
        records.sort(key=lambda item: item[0])

        if not records:
            raise ValueError(
                f"No validation records found for round {round_number}"
            )

    return round_data


def main():
    if not EVALUATIONS_FILE.exists():
        raise FileNotFoundError(EVALUATIONS_FILE)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    round_data = load_round_data(EVALUATIONS_FILE)

    labels = {
        0: "Round 0: dense baseline",
        7: "Round 7: 21.1% weights remaining",
        18: "Round 18: 1.85% weights remaining",
    }

    plt.figure(figsize=(10, 6))

    for round_number in SELECTED_ROUNDS:
        records = round_data[round_number]
        iterations = [record[0] for record in records]
        losses = [record[1] for record in records]

        plt.plot(
            iterations,
            losses,
            label=labels[round_number],
        )

    plt.title("Validation Loss During Training")
    plt.xlabel("Training iteration")
    plt.ylabel("Validation loss")
    plt.xlim(left=0)
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(OUTPUT_FILE, dpi=150)
    plt.close()

    print(f"Plot written: {OUTPUT_FILE}")
    for round_number in SELECTED_ROUNDS:
        print(
            f"Round {round_number}: "
            f"{len(round_data[round_number])} validation records"
        )


if __name__ == "__main__":
    main()
