
#!/usr/bin/env python3

import argparse
import csv
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ARCHITECTURE = [
    (784, 300),
    (300, 100),
    (100, 10),
]

EXPECTED_MASK_SIZES = [784 * 300, 300 * 100, 100 * 10]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
NNLIB_DATA_DIR = PROJECT_ROOT.parent / "NNLib" / "data"


# ------------------------------------------------------------
# Checkpoint loader
# ------------------------------------------------------------

def load_checkpoint(path):
    """
    Read NNLib's binary checkpoint format.

    Format:
      int32: number of layers

      For each layer:
        int32: weight rows
        int32: weight columns
        float32[rows * columns]: weights
        float32[columns]: biases

    NNLib stores weights in (input, output) orientation.
    """

    raw = path.read_bytes()
    offset = 0

    def read_int():
        nonlocal offset

        if offset + 4 > len(raw):
            raise ValueError("Unexpected end of checkpoint")

        value = struct.unpack_from("<i", raw, offset)[0]
        offset += 4
        return value

    def read_floats(count):
        nonlocal offset

        byte_count = count * 4

        if offset + byte_count > len(raw):
            raise ValueError("Unexpected end of checkpoint")

        values = np.frombuffer(
            raw,
            dtype="<f4",
            count=count,
            offset=offset,
        ).copy()

        offset += byte_count
        return values

    layer_count = read_int()

    if layer_count != len(ARCHITECTURE):
        raise ValueError(
            f"Expected {len(ARCHITECTURE)} layers, "
            f"found {layer_count}"
        )

    layers = []

    for layer_index, (expected_in, expected_out) in enumerate(
        ARCHITECTURE
    ):
        rows = read_int()
        cols = read_int()

        if (rows, cols) != (expected_in, expected_out):
            raise ValueError(
                f"Layer {layer_index}: expected "
                f"{expected_in}x{expected_out}, "
                f"found {rows}x{cols}"
            )

        weights = read_floats(rows * cols).reshape(rows, cols)
        biases = read_floats(cols)

        layers.append((weights, biases))

    if offset != len(raw):
        raise ValueError(
            f"Unexpected trailing checkpoint data: "
            f"{len(raw) - offset} bytes"
        )

    return layers


# ------------------------------------------------------------
# Mask loader
# ------------------------------------------------------------

def load_masks(path):
    """
    Load masks.csv and apply the same validation rules
    as the C++ load_masks_csv() implementation.
    """

    masks = [
        np.zeros(size, dtype=np.uint8)
        for size in EXPECTED_MASK_SIZES
    ]

    seen = [
        np.zeros(size, dtype=np.uint8)
        for size in EXPECTED_MASK_SIZES
    ]

    with path.open("r", newline="") as file:
        reader = csv.reader(file)

        header = next(reader, None)

        if header != ["layer", "weight_index", "active"]:
            raise ValueError("Invalid mask CSV header")

        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue

            if len(row) != 3:
                raise ValueError(
                    f"Malformed mask CSV row at line {line_number}"
                )

            try:
                layer = int(row[0])
                index = int(row[1])
                active = int(row[2])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid integer at line {line_number}"
                ) from exc

            if layer < 0 or layer >= len(masks):
                raise ValueError(
                    f"Invalid layer at line {line_number}"
                )

            if index < 0 or index >= len(masks[layer]):
                raise ValueError(
                    f"Invalid weight index at line {line_number}"
                )

            if active not in (0, 1):
                raise ValueError(
                    f"Invalid active value at line {line_number}"
                )

            if seen[layer][index]:
                raise ValueError(
                    f"Duplicate mask entry at line {line_number}"
                )

            masks[layer][index] = active
            seen[layer][index] = 1

    for layer_index, entries in enumerate(seen):
        if not np.all(entries):
            missing = int(np.count_nonzero(entries == 0))
            raise ValueError(
                f"Mask layer {layer_index} has "
                f"{missing} missing entries"
            )

    return masks


# ------------------------------------------------------------
# MNIST loader
# ------------------------------------------------------------

def load_mnist_test_images(path):
    """
    Read the original MNIST IDX image file.

    Pixels are converted to FP32 and normalized by 255,
    matching NNLib's load_images() implementation.
    """

    raw = path.read_bytes()

    if len(raw) < 16:
        raise ValueError("MNIST image file is too short")

    magic, count, rows, cols = struct.unpack_from(">IIII", raw, 0)

    if magic != 2051:
        raise ValueError(f"Invalid MNIST image magic: {magic}")

    expected_bytes = 16 + count * rows * cols

    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unexpected MNIST file size: "
            f"expected {expected_bytes}, found {len(raw)}"
        )

    pixels = np.frombuffer(
        raw,
        dtype=np.uint8,
        offset=16,
    ).copy()

    images = pixels.reshape(count, rows * cols)
    images = images.astype(np.float32) / 255.0

    if images.shape[1] != 784:
        raise ValueError(
            f"Expected 784 input features, found {images.shape[1]}"
        )

    return torch.from_numpy(images)


# ------------------------------------------------------------
# Dense PyTorch inference
# ------------------------------------------------------------

class DenseModel:

    def __init__(self, checkpoint_layers, masks):
        self.layers = []

        for (weights, biases), mask in zip(
            checkpoint_layers, masks
        ):
            input_size, output_size = weights.shape

            # Apply the pruning mask using its flattened
            # row-major indexing.
            masked_weights = (
                weights * mask.reshape(input_size, output_size)
            )

            # PyTorch Linear expects (output, input).
            weight_tensor = torch.from_numpy(
                masked_weights.T.copy()
            )

            bias_tensor = torch.from_numpy(biases.copy())

            self.layers.append(
                (weight_tensor, bias_tensor)
            )

    def forward(self, x):
        for index, (weight, bias) in enumerate(self.layers):
            x = F.linear(x, weight, bias)

            if index < 2:
                x = F.relu(x)

        return x


# ------------------------------------------------------------
# CSR construction
# ------------------------------------------------------------

def make_csr_layer(weights, mask):
    """
    Construct a PyTorch CSR matrix representing W^T.

    Original NNLib weight orientation:
        (input, output)

    CSR orientation:
        (output, input)

    The mask determines which entries are stored.
    Numeric zero values are retained if their mask is active.
    """

    input_size, output_size = weights.shape

    weight_matrix = weights.T
    mask_matrix = mask.reshape(
        input_size, output_size
    ).T

    # Find active coordinates in row-major order.
    row_indices, col_indices = np.nonzero(mask_matrix)

    row_counts = np.bincount(
        row_indices,
        minlength=output_size,
    )

    crow_indices = np.zeros(
        output_size + 1,
        dtype=np.int64,
    )

    crow_indices[1:] = np.cumsum(row_counts)

    values = weight_matrix[
        row_indices, col_indices
    ].astype(np.float32, copy=True)

    return torch.sparse_csr_tensor(
        torch.from_numpy(crow_indices),
        torch.from_numpy(col_indices.astype(np.int64)),
        torch.from_numpy(values),
        size=(output_size, input_size),
        dtype=torch.float32,
        device="cpu",
    )


# ------------------------------------------------------------
# CSR PyTorch inference
# ------------------------------------------------------------

class CSRModel:

    def __init__(self, checkpoint_layers, masks):
        self.layers = []

        for (weights, biases), mask in zip(
            checkpoint_layers, masks
        ):
            sparse_weight = make_csr_layer(weights, mask)
            bias_tensor = torch.from_numpy(biases.copy())

            self.layers.append(
                (sparse_weight, bias_tensor)
            )

    def forward(self, x):
        for index, (weight, bias) in enumerate(self.layers):
            # weight: (output, input)
            # x.T:    (input, batch)
            # result: (output, batch)
            x = torch.sparse.mm(weight, x.T).T

            x = x + bias

            if index < 2:
                x = F.relu(x)

        return x


# ------------------------------------------------------------
# Correctness validation
# ------------------------------------------------------------

def validate_models(dense_model, csr_model, images):
    print("\nRunning dense-versus-CSR correctness test...")

    with torch.inference_mode():
        dense_output = dense_model.forward(images)
        csr_output = csr_model.forward(images)

    difference = torch.abs(dense_output - csr_output)

    max_difference = difference.max().item()
    mean_difference = difference.mean().item()

    dense_predictions = dense_output.argmax(dim=1)
    csr_predictions = csr_output.argmax(dim=1)

    agreement = (
        dense_predictions == csr_predictions
    ).float().mean().item() * 100.0

    print(f"Test images:          {images.shape[0]}")
    print(f"Maximum abs diff:     {max_difference:.9g}")
    print(f"Mean abs diff:        {mean_difference:.9g}")
    print(f"Prediction agreement: {agreement:.4f}%")

    if not torch.allclose(
        dense_output,
        csr_output,
        rtol=1e-4,
        atol=1e-5,
    ):
        raise RuntimeError(
            "Dense and CSR outputs failed numerical equivalence"
        )

    if agreement != 100.0:
        raise RuntimeError(
            "Dense and CSR predictions do not agree on all examples"
        )

    print("\nPASS: Dense and CSR outputs are numerically equivalent.")


# ------------------------------------------------------------
# Benchmarking
# ------------------------------------------------------------

import time
import statistics


BATCH_SIZES = [1, 8, 32, 64, 256]
WARMUP_ITERATIONS = 100
ITERATIONS_PER_BLOCK = 1000
MEASUREMENT_BLOCKS = 5


def run_forward(model, batch):
    """
    Execute one forward pass and read one output value.

    The scalar read keeps an observable result from each pass,
    similar to the sink used in the C++ benchmark.
    """
    output = model.forward(batch)
    return output[-1, -1].item()


def warmup_model(model, batch):
    with torch.inference_mode():
        for _ in range(WARMUP_ITERATIONS):
            run_forward(model, batch)


def measure_block(model, batch):
    """
    Measure average latency per forward pass in one block.
    """
    with torch.inference_mode():
        start = time.perf_counter_ns()

        for _ in range(ITERATIONS_PER_BLOCK):
            run_forward(model, batch)

        end = time.perf_counter_ns()

    elapsed_ns = end - start

    return elapsed_ns / ITERATIONS_PER_BLOCK / 1000.0


def summarize_measurements(latencies, batch_size):
    """
    Summarize the five block-level average latencies.
    """
    median_latency = statistics.median(latencies)
    mean_latency = statistics.mean(latencies)

    stddev_latency = statistics.stdev(latencies)

    throughput = (
        batch_size * 1_000_000.0 / median_latency
    )

    return {
        "median_latency_us": median_latency,
        "mean_latency_us": mean_latency,
        "stddev_latency_us": stddev_latency,
        "throughput_examples_per_sec": throughput,
    }


def benchmark_models(dense_model, csr_model, images, round_number):
    """
    Benchmark dense and CSR PyTorch inference.

    Models and input batches are constructed outside timing.
    Execution order alternates between measurement blocks.
    """

    output_path = (
        RESULTS_DIR
        / "analysis"
        / "inference"
        / "latency"
        / "raw"
        / "pytorch"
        / "round_sweep"
        / f"pytorch_inference_round_{round_number:02d}.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []

    for batch_size in BATCH_SIZES:
        batch = images[:batch_size].contiguous()

        print(f"\nBatch size: {batch_size}")

        # Warm up both implementations outside timing.
        warmup_model(dense_model, batch)
        warmup_model(csr_model, batch)

        dense_latencies = []
        csr_latencies = []

        for block in range(MEASUREMENT_BLOCKS):
            print(
                f"  Measurement block "
                f"{block + 1}/{MEASUREMENT_BLOCKS}"
            )

            # Alternate execution order to reduce systematic bias.
            if block % 2 == 0:
                dense_time = measure_block(dense_model, batch)
                csr_time = measure_block(csr_model, batch)
            else:
                csr_time = measure_block(csr_model, batch)
                dense_time = measure_block(dense_model, batch)

            dense_latencies.append(dense_time)
            csr_latencies.append(csr_time)

        dense_summary = summarize_measurements(
            dense_latencies, batch_size
        )

        csr_summary = summarize_measurements(
            csr_latencies, batch_size
        )

        results.append({
            "round": round_number,
            "batch_size": batch_size,
            "implementation": "PyTorch_Dense",
            **dense_summary,
        })

        results.append({
            "round": round_number,
            "batch_size": batch_size,
            "implementation": "PyTorch_CSR",
            **csr_summary,
        })

        print(
            f"  Dense median: {dense_summary['median_latency_us']:.3f} us"
        )

        print(
            f"  CSR median:   {csr_summary['median_latency_us']:.3f} us"
        )

        print(
            f"  Dense/CSR speedup: "
            f"{dense_summary['median_latency_us'] / csr_summary['median_latency_us']:.3f}x"
        )

    fieldnames = [
        "round",
        "batch_size",
        "implementation",
        "median_latency_us",
        "mean_latency_us",
        "stddev_latency_us",
        "throughput_examples_per_sec",
        "measurement_blocks",
        "iterations_per_block",
        "warmup_iterations",
    ]

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results:
            writer.writerow({
                **result,
                "measurement_blocks": MEASUREMENT_BLOCKS,
                "iterations_per_block": ITERATIONS_PER_BLOCK,
                "warmup_iterations": WARMUP_ITERATIONS,
            })

    print(f"\nBenchmark results saved to: {output_path}")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="PyTorch dense-versus-CSR correctness test"
    )

    parser.add_argument(
        "--round",
        type=int,
        default=7,
        help="IMP round to validate (default: 7)",
    )

    args = parser.parse_args()

    if not 0 <= args.round <= 18:
        parser.error("Round must be between 0 and 18")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    round_directory = (
        RESULTS_DIR
        / "imp_full"
        / f"round_{args.round:02d}"
    )

    checkpoint_path = round_directory / "best_model.bin"
    mask_path = round_directory / "masks.csv"

    images_path = (
        NNLIB_DATA_DIR / "t10k-images-idx3-ubyte"
    )

    for path in (
        checkpoint_path,
        mask_path,
        images_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    print("PyTorch:", torch.__version__)
    print("Threads:", torch.get_num_threads())
    print("Round:", args.round)
    print("Checkpoint:", checkpoint_path)
    print("Masks:", mask_path)
    print("MNIST:", images_path)

    print("\nLoading checkpoint...")
    checkpoint_layers = load_checkpoint(checkpoint_path)

    print("Loading masks...")
    masks = load_masks(mask_path)

    for index, mask in enumerate(masks):
        active = int(np.count_nonzero(mask))
        total = len(mask)

        print(
            f"Layer {index}: {active:,}/{total:,} active "
            f"({100.0 * active / total:.3f}% remaining)"
        )

    print("\nLoading MNIST test images...")
    images = load_mnist_test_images(images_path)

    print("Images:", tuple(images.shape))
    print("Dtype:", images.dtype)

    print("\nConstructing dense model...")
    dense_model = DenseModel(checkpoint_layers, masks)

    print("Constructing CSR model...")
    csr_model = CSRModel(checkpoint_layers, masks)

    validate_models(dense_model, csr_model, images)

    print("\nStarting PyTorch inference benchmark...")
    benchmark_models(
        dense_model,
        csr_model,
        images,
        args.round,
    )


if __name__ == "__main__":
    main()
