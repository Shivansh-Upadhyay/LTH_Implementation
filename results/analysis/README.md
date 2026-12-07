# LTH Implementation — Results and Analysis

This directory contains the derived results, tables, plots, and benchmark data for the Lottery Ticket Hypothesis (LTH) implementation.

The analysis covers:

- Iterative magnitude pruning (IMP) on fully connected MNIST.
- Accuracy, sparsity, and early-stopping behaviour across pruning rounds.
- Dense versus CSR sparse inference.
- Inference latency comparisons between the C++ NNLib implementation and PyTorch.
- Storage requirements of dense and CSR representations.
- Repeatability measurements across independent benchmark runs.

All paths below are relative to `results/analysis/`.

---

## 1. Directory structure

```text
analysis/
├── lth/
│   ├── figures/
│   └── tables/
├── inference/
│   ├── latency/
│   │   ├── figures/
│   │   │   └── historical/
│   │   ├── tables/
│   │   └── raw/
│   │       ├── cpp/
│   │       │   ├── round_sweep/
│   │       │   ├── repeatability/
│   │       │   ├── preliminary/
│   │       │   └── historical/
│   │       └── pytorch/
│   │           ├── round_sweep/
│   │           └── repeatability/
│   └── storage/
│       ├── figures/
│       └── tables/
└── README.md
```

### Directory conventions

| Directory | Contents |
|---|---|
| `lth/figures/` | Plots describing training, pruning, and sparsity |
| `lth/tables/` | Derived LTH experiment tables |
| `inference/latency/figures/` | Latency and speedup plots |
| `inference/latency/tables/` | Consolidated benchmark and repeatability summaries |
| `inference/latency/raw/` | Individual benchmark measurements |
| `inference/storage/figures/` | Dense versus CSR storage plot |
| `inference/storage/tables/` | Storage comparison data |

The `historical/` directories preserve earlier analysis artifacts and benchmark files. They are retained for traceability and are not the primary figures used in the current analysis.

---

## 2. LTH experiment overview

The experiment implements iterative magnitude pruning on a fully connected MNIST network.

| Setting | Configuration |
|---|---|
| Architecture | LeNet-300-100 |
| Dataset | MNIST |
| Initial trainable weights | 266,200 |
| Training iterations per round | 50,000 |
| Batch size | 60 |
| Optimizer | Adam |
| Learning rate | 0.0012 |
| Initialization | Gaussian Glorot |
| Training / validation / test split | 55,000 / 5,000 / 10,000 |
| Random seed | 42 |
| Pruning strategy | Layer-wise iterative magnitude pruning |
| Pruning rounds | 19 |
| Weight reset | Surviving weights reset to original initialization |
| Bias pruning | Biases are not pruned |

The output layer uses a lower pruning rate than the other weight layers. The pruning mask is maintained across rounds.

### Final pruning result

| Metric | Result |
|---|---:|
| Total IMP rounds | 19 |
| Final round | 18 |
| Initial weights | 266,200 |
| Active weights in round 18 | 4,936 |
| Weights remaining | 1.854% |
| Final sparsity | 98.146% |

The experiment completed 950,000 training iterations across the 19 IMP rounds.

### Accuracy and sparsity

![Accuracy versus sparsity](lth/figures/accuracy_vs_sparsity.png)

This plot shows how test accuracy changes as the network becomes progressively sparser.

Underlying data: `lth/tables/summary.csv` and `lth/tables/consolidated_round_results.csv`.

### Early-stopping behaviour

![Early stopping versus sparsity](lth/figures/early_stopping_vs_sparsity.png)

Early stopping is measured using the iteration corresponding to minimum validation loss.

Selected observations:

| Round | Weights remaining | Early-stop iteration |
|---:|---:|---:|
| 0 | 100.000% | 7,600 |
| 4 | 41.053% | 4,200 |
| 7 | 21.074% | 3,800 |
| 12 | 6.955% | 4,100 |
| 18 | 1.854% | 9,200 |

The early-stopping iteration is not monotonically decreasing with sparsity. In particular, the final round requires more iterations to reach its minimum recorded validation loss than the intermediate rounds.

Data: `lth/tables/early_stopping_vs_sparsity.csv`.

### Layer-wise sparsity

![Layer sparsity versus pruning round](lth/figures/layer_sparsity_vs_round.png)

Final layer-wise results:

| Layer | Final sparsity | Active weights |
|---|---:|---:|
| Input → Hidden 1 | 98.198% | 4,239 |
| Hidden 1 → Hidden 2 | 98.190% | 543 |
| Hidden 2 → Output | 84.600% | 154 |

Data: `lth/tables/layer_sparsity.csv`.

### Validation loss

![Validation loss versus iteration](lth/figures/validation_loss_vs_iteration.png)

The plot includes validation-loss histories for rounds 0, 7, and 18. Each history contains 500 validation records.

---

## 3. Dense versus CSR storage

The storage analysis compares dense FP32 weight storage against CSR sparse storage, including the storage required for CSR values and indices.

![Storage versus sparsity](inference/storage/figures/storage_vs_sparsity.png)

### Main findings

- CSR first becomes smaller than dense storage at round 4, at approximately 58.95% sparsity.
- At round 7 (78.93% sparsity), CSR reduces storage by 57.70%.
- At round 18 (98.15% sparsity), CSR reduces storage by 96.14%.
- At low sparsity, CSR can require more storage than dense representation because its indices and row pointers introduce additional overhead.

The complete per-round measurements are in `inference/storage/tables/storage_comparison.csv`.

---

## 4. Inference latency analysis

Four inference implementations were benchmarked:

| Label | Implementation |
|---|---|
| A | NNLib dense FP32 with masked weights |
| B | Custom C++ CSR FP32 |
| C | PyTorch dense CPU FP32 |
| D | PyTorch CSR CPU FP32 |

All implementations use the same network weights, inputs, data type, and batch sizes.

Batch sizes tested: `1, 8, 32, 64, 256`.

The benchmark uses 100 warm-up iterations followed by 5 blocks of 1,000 forward passes. Results are summarized using median latency, mean, standard deviation, and throughput.

### Latency comparison

![Inference latency comparison](inference/latency/figures/latency_comparison.png)

The plot compares dense and sparse inference latency across the tested pruning rounds and batch sizes.

### Speedup versus sparsity

![Inference speedup versus sparsity](inference/latency/figures/speedup_vs_sparsity.png)

Speedup is expressed as:

`Dense latency / CSR latency`

Values above 1 indicate that CSR is faster; values below 1 indicate that dense inference is faster.

### Main findings

**Custom C++ implementation**

- At round 7, dense inference is faster than CSR for every tested batch size.
- At rounds 12 and 18, CSR is faster than dense inference for every tested batch size.
- The measured dense-to-CSR speedup at round 18 ranges from approximately 7.65× to 9.70× across the tested batch sizes.

**PyTorch implementation**

- At batch size 1, dense inference is faster for all three tested rounds (7, 12, and 18).
- At rounds 12 and 18, CSR is faster for batch sizes 8, 32, 64, and 256.
- At round 7, results are mixed: CSR has a small measured advantage at batch sizes 32 and 64, while dense is faster at the other tested batch sizes.

Full per-round, per-batch measurements are retained in the CSV files under `inference/latency/tables/` and `inference/latency/raw/`.

These results should be interpreted within each framework. The C++ and PyTorch timed paths have different framework and execution overheads, so cross-framework speed comparisons require care.

---

## 5. Benchmark repeatability

Independent benchmark runs were collected for pruning rounds 7, 12, and 18 for both C++ and PyTorch, with three runs per configuration.

Files:

- `inference/latency/tables/combined_inference_repeatability.csv`
- `inference/latency/tables/inference_repeatability_summary.csv`

Raw measurements are retained under:

- `inference/latency/raw/cpp/repeatability/`
- `inference/latency/raw/pytorch/repeatability/`

### Repeatability plot

![Speedup repeatability coefficient of variation](inference/latency/figures/speedup_repeatability_cv.png)

The coefficient of variation is calculated from the sample standard deviation of the paired speedup measurements divided by their mean, expressed as a percentage.

This is a descriptive measure of variability across three runs. The small number of repetitions should be considered when interpreting it.

---

## 6. Reproducing the analysis

Run commands from the project root.

Use the project virtual environment for Python analysis scripts.

### LTH tables and plots

```bash
.venv/bin/python scripts/build_consolidated_results.py
.venv/bin/python scripts/analyze_results.py
.venv/bin/python scripts/plot_early_stopping_vs_sparsity.py
.venv/bin/python scripts/plot_layer_sparsity.py
.venv/bin/python scripts/plot_validation_loss.py
```

### Storage analysis

```bash
.venv/bin/python scripts/analyze_sparse_storage.py
.venv/bin/python scripts/plot_sparse_storage.py
```

### Inference plots

```bash
.venv/bin/python scripts/plot_inference_latency_comparison.py
.venv/bin/python scripts/plot_inference_speedup_vs_sparsity.py
.venv/bin/python scripts/plot_speedup_repeatability.py
```

The plotting scripts consume existing CSV data. They do not rerun the underlying training or benchmark experiments.

The C++ and PyTorch benchmark programs are separate workloads and are not invoked by the commands above.

---

## 7. Data provenance and interpretation

- CSV files in `lth/tables/` contain derived training and pruning summaries.
- CSV files in `inference/latency/tables/` contain consolidated inference measurements and repeatability summaries.
- CSV files in `inference/latency/raw/` preserve individual benchmark measurements.
- CSV files in `inference/storage/tables/` contain derived storage comparisons.
- Figures in the `figures/` directories are generated visualizations of the corresponding data.

Some historical and preliminary benchmark files are preserved for traceability. They should not automatically be treated as the primary dataset for current conclusions.

The repeatability CSVs are retained as measured data; their original run-generation workflow is not currently documented by a repository script.

For exact numerical values, refer to the CSV files rather than estimating values from plots.

---

## 8. Summary

The completed analysis establishes the following observations:

1. The LTH experiment completed 19 IMP rounds, reaching 98.146% sparsity with 4,936 active weights.
2. Final layer-wise sparsity is not uniform: the two hidden weight layers are approximately 98.2% sparse, while the output layer is 84.6% sparse.
3. CSR storage becomes smaller than dense storage at approximately 58.95% sparsity.
4. At round 18, CSR storage is 96.14% smaller than dense storage.
5. In the custom C++ implementation, CSR inference is slower at round 7 but faster at rounds 12 and 18 for every tested batch size.
6. In PyTorch, the relative performance of CSR depends on both sparsity and batch size; sparse inference is not universally faster.
7. Repeatability measurements are available for rounds 7, 12, and 18, with three independent runs per configuration.

These findings describe the measured implementation and benchmark environment. They should not be generalized to all neural-network architectures, hardware platforms, or sparse-kernel implementations without further experiments.
