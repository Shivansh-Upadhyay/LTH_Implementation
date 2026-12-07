
#!/usr/bin/env python3

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "analysis" / "lth" / "tables"
FIGURES = RESULTS / "analysis" / "lth" / "figures"

EXPECTED_LAYER_SIZES = {
    0: 235200,
    1: 30000,
    2: 1000,
}
TOTAL_WEIGHTS = sum(EXPECTED_LAYER_SIZES.values())

CONTROL_RUNS = [
    ("seed_1007", RESULTS / "reinit_control_round_07"),
    ("seed_1008", RESULTS / "reinit_control_round_07_seed_1008"),
    ("seed_1009", RESULTS / "reinit_control_round_07_seed_1009"),
    ("seed_1010", RESULTS / "reinit_control_round_07_seed_1010"),
    ("seed_1011", RESULTS / "reinit_control_round_07_seed_1011"),
]


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def number(row, field):
    value = row.get(field, "")
    if value == "":
        raise ValueError(f"Missing value for {field}: {row}")

    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite value for {field}: {row}")

    return result


def select_best_checkpoint(rows):
    """Select the checkpoint with minimum validation loss."""
    if not rows:
        raise ValueError("No evaluation records found.")

    return min(rows, key=lambda row: number(row, "validation_loss"))


def read_mask(path):
    rows = read_csv(path)

    active_by_layer = {layer: 0 for layer in EXPECTED_LAYER_SIZES}
    seen_indices = {layer: set() for layer in EXPECTED_LAYER_SIZES}
    total_rows = 0

    for row in rows:
        layer = int(row["layer"])
        index = int(row["weight_index"])
        active = int(row["active"])

        if layer not in EXPECTED_LAYER_SIZES:
            raise ValueError(f"Unexpected layer {layer} in {path}")

        if active not in (0, 1):
            raise ValueError(f"Invalid mask value {active} in {path}")

        if index < 0 or index >= EXPECTED_LAYER_SIZES[layer]:
            raise ValueError(f"Invalid weight index in {path}: {row}")

        if index in seen_indices[layer]:
            raise ValueError(f"Duplicate weight index in {path}: {row}")

        seen_indices[layer].add(index)
        active_by_layer[layer] += active
        total_rows += 1

    for layer, expected_size in EXPECTED_LAYER_SIZES.items():
        actual_size = len(seen_indices[layer])
        if actual_size != expected_size:
            raise ValueError(
                f"{path}: layer {layer} has {actual_size} entries; "
                f"expected {expected_size}"
            )

    if total_rows != TOTAL_WEIGHTS:
        raise ValueError(
            f"{path}: found {total_rows} weights; expected {TOTAL_WEIGHTS}"
        )

    return active_by_layer


def mask_metrics(active_by_layer):
    active = sum(active_by_layer.values())
    remaining = 100.0 * active / TOTAL_WEIGHTS

    return {
        "active_weights": active,
        "total_weights": TOTAL_WEIGHTS,
        "remaining_weights_percent": remaining,
        "sparsity_percent": 100.0 - remaining,
        "active_layer_0": active_by_layer[0],
        "active_layer_1": active_by_layer[1],
        "active_layer_2": active_by_layer[2],
    }


def evaluation_metrics(row):
    return {
        "best_iteration": int(row["iteration"]),
        "validation_loss": number(row, "validation_loss"),
        "validation_accuracy_percent":
            100.0 * number(row, "validation_accuracy"),
        "test_loss": number(row, "test_loss"),
        "test_accuracy_percent":
            100.0 * number(row, "test_accuracy"),
    }


def make_result(condition, round_number, initialization, row, mask):
    result = {
        "condition": condition,
        "round": round_number,
        "initialization": initialization,
    }
    result.update(evaluation_metrics(row))
    result.update(mask_metrics(mask))
    return result


def analyze_dense():
    path = RESULTS / "dense_baseline.csv"
    rows = read_csv(path)

    validation_rows = [
        row for row in rows if row["record_type"] == "validation"
    ]
    best = select_best_checkpoint(validation_rows)

    final_test_rows = [
        row for row in rows if row["record_type"] == "final_test"
    ]

    if len(final_test_rows) != 1:
        raise ValueError(
            f"Expected one final_test record in {path}; "
            f"found {len(final_test_rows)}"
        )

    final_test = final_test_rows[0]

    if int(final_test["iteration"]) != int(best["iteration"]):
        raise ValueError(
            "Dense final_test record does not match the "
            "minimum-validation-loss checkpoint."
        )

    full_mask = dict(EXPECTED_LAYER_SIZES)

    return make_result(
        "dense_baseline",
        "",
        "original_initialization",
        {
            **best,
            "test_loss": final_test["test_loss"],
            "test_accuracy": final_test["test_accuracy"],
        },
        full_mask,
    )


def analyze_imp():
    path = RESULTS / "imp_full" / "evaluations.csv"
    rows = read_csv(path)

    rounds = sorted({int(row["round"]) for row in rows})
    if rounds != list(range(19)):
        raise ValueError(f"Expected IMP rounds 0–18; found {rounds}")

    results = []

    for round_number in rounds:
        round_rows = [
            row for row in rows
            if int(row["round"]) == round_number
        ]
        best = select_best_checkpoint(round_rows)

        mask_path = (
            RESULTS / "imp_full" /
            f"round_{round_number:02d}" / "masks.csv"
        )
        mask = read_mask(mask_path)

        results.append(
            make_result(
                "imp_ticket",
                round_number,
                "original_initialization",
                best,
                mask,
            )
        )

    return results


def analyze_controls():
    results = []

    # All five controls use the exact same round-07 mask.
    mask_path = RESULTS / "imp_full" / "round_07" / "masks.csv"
    mask = read_mask(mask_path)

    for seed_label, directory in CONTROL_RUNS:
        rows = read_csv(directory / "evaluations.csv")
        best = select_best_checkpoint(rows)

        results.append(
            make_result(
                "reinitialization_control",
                7,
                seed_label,
                best,
                mask,
            )
        )

    return results


def write_summary(results):
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / "summary.csv"

    fieldnames = [
        "condition",
        "round",
        "initialization",
        "best_iteration",
        "validation_loss",
        "validation_accuracy_percent",
        "test_loss",
        "test_accuracy_percent",
        "active_weights",
        "total_weights",
        "remaining_weights_percent",
        "sparsity_percent",
        "active_layer_0",
        "active_layer_1",
        "active_layer_2",
    ]

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Summary written: {path}")


def make_accuracy_plot(results):
    fig, ax = plt.subplots(figsize=(9, 6))

    dense = next(
        row for row in results
        if row["condition"] == "dense_baseline"
    )
    imp = sorted(
        [
            row for row in results
            if row["condition"] == "imp_ticket"
        ],
        key=lambda row: int(row["round"]),
    )
    controls = [
        row for row in results
        if row["condition"] == "reinitialization_control"
    ]

    # Horizontal axis is percentage of weights remaining,
    # not percentage pruned.
    ax.scatter(
        [dense["remaining_weights_percent"]],
        [dense["test_accuracy_percent"]],
        label="Dense baseline",
        marker="D",
        s=75,
    )

    ax.plot(
        [row["remaining_weights_percent"] for row in imp],
        [row["test_accuracy_percent"] for row in imp],
        marker="o",
        label="IMP: original initialization",
    )

    ax.scatter(
        [row["remaining_weights_percent"] for row in controls],
        [row["test_accuracy_percent"] for row in controls],
        marker="x",
        s=75,
        label="Round 07: fresh initialization",
    )

    ax.set_xlabel("Weights remaining (%)")
    ax.set_ylabel("Test accuracy at best-validation checkpoint (%)")
    ax.set_title("Lottery Ticket Hypothesis: MNIST Results")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / "accuracy_vs_sparsity.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)

    print(f"Plot written: {path}")


def main():
    print("Analyzing LTH-I experiment results...")

    dense = analyze_dense()
    imp = analyze_imp()
    controls = analyze_controls()

    results = [dense] + imp + controls

    write_summary(results)
    make_accuracy_plot(results)

    print()
    print(f"IMP rounds analyzed: {len(imp)}")
    print(f"Reinitialization controls analyzed: {len(controls)}")
    print(f"Total summary rows: {len(results)}")
    print(f"Round 18 remaining weights: "
          f"{imp[-1]['remaining_weights_percent']:.3f}%")
    print("Analysis completed successfully.")


if __name__ == "__main__":
    main()
