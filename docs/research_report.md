# Lottery Ticket Hypothesis Implementation: Prototype Research Report

## Abstract

This report documents a C++17 implementation and empirical study of iterative magnitude pruning (IMP) on a fully connected MNIST classifier. The implementation trains a dense network, prunes low-magnitude weights layer by layer, and retrains masked networks after restoring the original initialization. It also includes a fixed-mask reinitialisation control, a custom compressed sparse row (CSR) inference implementation, storage accounting, dense-versus-sparse correctness tests, and C++/PyTorch CPU timing studies.

The recorded original-initialisation experiment reaches 98.49% test accuracy at round 07 (78.926% sparse) and retains 97.55% at round 18 (98.146% sparse). In the storage accounting, CSR first uses fewer bytes than dense weights at round 04. C++ round 18 CSR speedups range from 7.647x to 9.698x for the tested batch sizes, while PyTorch round 18 is slower for batch size 1 and faster for batches 8–256. These are results of this implementation and recorded environment, not a proof of the Lottery Ticket Hypothesis or a universal performance claim.

## Research objectives and scope

The project evaluates four implementation questions: whether the prescribed IMP schedule produces accurate sparse tickets; how a fixed round 07 mask behaves when its surviving weights are independently reinitialised; whether a custom CSR network agrees numerically with a dense network using the same mask; and how storage and measured inference latency vary with sparsity and batch size. The study is limited to one fully connected MNIST architecture, one original initialization seed, five control seeds, a custom CSR implementation, and the recorded CPU/software environment.

Directly inspected implementation facts are distinguished from values recorded in project outputs. Interpretations of trends are described as such. The report does not claim to establish the hypothesis beyond these experiments.

## Theoretical background

Frankle and Carbin's Lottery Ticket Hypothesis (LTH) concerns a subnetwork of a randomly initialized neural network that, when trained in isolation from its original initialization, can reach accuracy comparable to the original dense network [1]. A winning ticket therefore involves both a sparse connectivity pattern and the initialization values associated with its surviving parameters. The paper studies pruning and retraining procedures including iterative magnitude pruning; this project implements one particular IMP-style experiment rather than a new pruning algorithm.

Pruning removes selected parameters, commonly those with small magnitudes, while a binary mask records which connections remain. Retraining the masked network from the original initialization tests the role of that initialization. A separate sparse inference implementation is needed to evaluate execution cost: sparsity alone does not guarantee lower storage or faster inference because sparse formats carry indices and require irregular access.

## Software architecture and dependencies

The project CMake configuration requires CMake 3.16 or newer, enforces C++17 (`CMAKE_CXX_STANDARD 17`, required, extensions disabled), and adds the sibling `../NNLib` project as a CMake subdirectory. Targets link to `nnlib::nnlib`. NNLib is an interface/header-only CMake target consumed through its network/layer, matrix, optimizer, initialization, data-loading, and serialization headers. The MNIST IDX files are loaded from `../NNLib/data/`. The sibling checkout has uncommitted changes in `init.h`, `layer.h`, and `network.h`, plus an initialization test: these add an explicit Glorot-normal initializer and overloads to select an initializer. The original `Dense(in,out,act,seed)` and `Network::add(in,out,act)` APIs remain and delegate to the former activation-based He-for-ReLU/Xavier-otherwise behavior. Thus, the additions preserve the existing automatic initialization behavior while allowing this project to request Glorot normal explicitly. The project does not pin the sibling dependency to a commit. The checked-in project does not pin compiler or Python package versions. Recorded experiment metadata reports AppleClang 15.0.0, CMake 4.5.0, macOS 26.3.1, x86_64, Intel Core i9-9980HK, 16 logical CPUs, and 32 GiB RAM; those are metadata claims, not independently captured machine-provenance records.

The Python analysis scripts use Python's standard library plus NumPy and Matplotlib; the PyTorch benchmark additionally imports PyTorch. Separate local environments are present, but no Python dependency lock or requirements file is checked in. The CMake build and core CTest passed in the workspace during review. No full training or benchmark was rerun for this report.

The project source is organized into experiment/training headers under `include/lth/`, executable entry points in `src/`, unit and equivalence tests in `tests/`, and analysis/benchmark scripts in `scripts/`. `run_imp_experiment` is called from `src/imp_main.cpp`; per-round result callbacks persist CSVs, masks, and checkpoints.

## Experimental setup

The network is a fully connected 784 → 300 → 100 → 10 classifier. Hidden layers use ReLU and the output layer uses the library's `Act::None`; the network's training/evaluation utilities determine the loss and metric calculation. It contains

`784 × 300 + 300 × 100 + 100 × 10 = 266,200`

trainable **weights**, excluding biases. The layers have 300 + 100 + 10 = 410 biases, for 266,610 total trainable scalar parameters. Biases are not included in the reported weight count or pruned by IMP. The architecture and Glorot-normal initialization calls are explicit in the experiment entry points; NNLib's initialization implementation uses a zero-mean Gaussian with a fan-based scale.

The dataset loader reads all 60,000 MNIST training examples, then uses a seeded split to produce 55,000 training and 5,000 validation examples; it loads the separate 10,000-example test set independently. Configuration defaults are batch size 60, 50,000 training iterations per run, validation every 100 iterations, Adam, learning rate 0.0012, and seed 42. These are iterations, not epochs. IMP assigns round-specific shuffle seeds by adding the round number to the base seed. Checkpoint selection uses minimum validation loss. In IMP, the test set is evaluated at every validation event (nominally 500 events per 50,000-iteration round), and its metrics are written alongside validation metrics. Control flow shows test values do not affect training, checkpoint selection, or pruning. The consolidated test result is the test metric recorded at the minimum-validation-loss event, not the final-iteration test metric. Repeated evaluation means this was not an untouched test set during the full IMP run; although it did not guide the algorithm, repeated visibility can influence human decisions and is a protocol limitation.

The dense baseline in `src/main.cpp` and round 00 in `src/imp_main.cpp` are separate executions through distinct entry points and write separate result records. The available evidence supports this distinction: the baseline CSV contains its own 500 validation records and final-test row, while IMP records round 00 in `results/imp_full/evaluations.csv` and persists round 00 checkpoints in its own directory. Both use the same architecture, seed 42, and listed training settings. Their 500 validation records match exactly, and both report 97.95% test accuracy at the best-validation iteration. The baseline program does not persist a checkpoint, so there is no baseline model file to compare with the IMP checkpoint. Thus these are separate training executions with matching recorded histories, not one shared checkpoint reported twice; model-file identity cannot be checked.

NNLib defines Glorot normal as a zero-mean normal distribution with standard deviation

`σ = √(2 / (fan_in + fan_out))`, with `fan_in = W.rows` and `fan_out = W.cols` for its input-by-output weight matrix. Equivalently, `Wᵢⱼ ~ 𝒩(0, σ²)`. The IMP and baseline entry points explicitly request `Init::GlorotNormal`; they do not rely on NNLib's activation-based default. NNLib retains its earlier constructor and `Network::add` overload, which select He initialization for ReLU and Xavier otherwise, preserving that prior automatic behavior.

## Iterative magnitude pruning methodology

`run_imp_experiment` validates the network, data shapes, and training settings. It captures an `InitializationSnapshot` before training; the snapshot includes each layer's weights **and biases**. It starts one all-active binary weight mask per layer. Round 00 is trained densely. Each following round trains under the cumulative masks using a newly constructed Adam optimizer, so optimizer state is reset each round.

The training loop records the best-validation checkpoint whenever validation loss improves and separately records the final-iteration checkpoint. Crucially, pruning is performed on the network left at the **final training iteration**, not on the best-validation checkpoint. For each layer, the pruner sorts currently active weights by absolute magnitude (ties are resolved by index) and removes `floor(fraction × active_count)` candidates. Pruning is layerwise, not global: hidden layers use 20% and the final output layer uses 10%. Biases are not candidates and are not masked. The pruner zeros removed weights and reapplies the mask.

After pruning, the initialization snapshot restores both weights and biases. The updated cumulative masks are then applied to weights, leaving surviving weights at their original initialization and removed weights zero. The next round trains this reset network with the mask. With 18 pruning rounds, the loop executes rounds 00–18, or 19 training runs, and terminates without pruning after the final round.

The round-completion callback in `src/imp_main.cpp` saves both the best-validation checkpoint and the final-iteration checkpoint separately. Reported per-round accuracy comes from the evaluation row at minimum validation loss; the next pruning operation instead reads final-iteration weights still present in the training network. This distinction is material: pruning does not use the saved best-validation checkpoint. The workflow is implemented in `include/lth/imp_experiment.h`, with pruning and snapshot behavior in `include/lth/magnitude_pruner.h`, `include/lth/initialization_snapshot.h`, and `include/lth/parameter_view.h`.

```mermaid
flowchart TD
    A[Build network with original initialization] --> B[Snapshot weights and biases]
    B --> C[Create all-active weight masks]
    C --> D[Train current round; fresh Adam optimizer]
    D --> E[At each validation event: record validation and test metrics]
    E --> F[Save best-validation and final-iteration checkpoints]
    F --> G{Round 18?}
    G -- Yes --> H[Stop]
    G -- No --> I[Prune final-iteration active weights layerwise]
    I --> J[Restore original weights and biases]
    J --> K[Reapply cumulative masks to weights]
    K --> D
```

## Original-initialisation experiment results

The following values are from `results/analysis/lth/tables/summary.csv`, cross-checked with the full IMP evaluation records and masks. Accuracy and sparsity are percentages. For each IMP round, the recorded test metric is from the same evaluation row as the minimum-validation-loss checkpoint; active weight count and sparsity are properties of that round's mask. The independently executed dense baseline is reported separately.

Round 07 is the highest-accuracy evaluated ticket at 98.49%, 0.54 percentage points above the 97.95% dense baseline. Round 18 is the sparsest evaluated ticket and is 0.40 points below that baseline. Accuracy does not decrease monotonically as sparsity increases: several intermediate sparse rounds exceed the baseline, with variation across rounds. The best individual result and the sparsest result are different tickets; neither establishes a general monotonic relationship. The consolidated summary reports validation loss, validation accuracy, and test loss for every row; the table exposes these alongside test accuracy and mask counts. `Dense` is the standalone baseline; `IMP 00` is the dense first run of IMP.

*Table 1. Validation and test metrics are from the best-validation event; active weights and sparsity describe the run's mask.*

| Run | Validation loss | Validation accuracy | Test loss | Test accuracy | Active weights | Sparsity |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.063422 | 98.42% | 0.077437 | 97.95% | 266,200 | 0.0000% |
| IMP 00 | 0.063422 | 98.42% | 0.077437 | 97.95% | 266,200 | 0.0000% |
| IMP 01 | 0.060303 | 98.16% | 0.067929 | 98.06% | 213,060 | 19.9624% |
| IMP 02 | 0.057958 | 98.46% | 0.069258 | 98.17% | 170,538 | 35.9361% |
| IMP 03 | 0.055207 | 98.36% | 0.066804 | 97.84% | 136,512 | 48.7183% |
| IMP 04 | 0.053551 | 98.60% | 0.062148 | 98.36% | 109,284 | 58.9467% |
| IMP 05 | 0.053270 | 98.30% | 0.057014 | 98.31% | 87,495 | 67.1319% |
| IMP 06 | 0.049553 | 98.48% | 0.056976 | 98.33% | 70,056 | 73.6829% |
| IMP 07 | 0.048649 | 98.66% | 0.052167 | 98.49% | 56,099 | 78.9260% |
| IMP 08 | 0.050253 | 98.42% | 0.056401 | 98.25% | 44,928 | 83.1225% |
| IMP 09 | 0.052659 | 98.46% | 0.055079 | 98.28% | 35,987 | 86.4812% |
| IMP 10 | 0.050970 | 98.56% | 0.053070 | 98.35% | 28,830 | 89.1698% |
| IMP 11 | 0.049941 | 98.68% | 0.058626 | 98.26% | 23,100 | 91.3223% |
| IMP 12 | 0.048682 | 98.52% | 0.058052 | 98.24% | 18,513 | 93.0455% |
| IMP 13 | 0.049826 | 98.50% | 0.059166 | 98.03% | 14,841 | 94.4249% |
| IMP 14 | 0.054405 | 98.24% | 0.061957 | 98.05% | 11,900 | 95.5297% |
| IMP 15 | 0.059345 | 98.02% | 0.065601 | 97.86% | 9,544 | 96.4147% |
| IMP 16 | 0.062562 | 98.02% | 0.070428 | 97.92% | 7,658 | 97.1232% |
| IMP 17 | 0.064644 | 97.92% | 0.074105 | 97.82% | 6,147 | 97.6908% |
| IMP 18 | 0.071456 | 97.72% | 0.085494 | 97.55% | 4,936 | 98.1458% |

![Best-validation-checkpoint test accuracy against percentage of weights remaining for the dense baseline, IMP rounds, and round 07 controls.](../results/analysis/lth/figures/accuracy_vs_sparsity.png)

*Figure 1. Horizontal axis: percentage of weights remaining. Vertical axis: test accuracy at the best-validation checkpoint. The plotted control points use the round 07 mask with fresh initializations.*

## Reinitialisation control experiment

This fixed-mask reinitialisation control is separate from the original-initialisation IMP results. It uses the round 07 mask, the same architecture/training procedure, and independent initialization seeds 1007–1011. The surviving weights are newly initialized while the mask remains fixed. The recorded control evaluations report final/best test values by seed; the supplied control summary has mean 97.776% and sample standard deviation 0.131 percentage points across five seeds, compared with 98.49% for original-initialisation round 07.

**Verification note.** The per-seed values and five-seed summary were verified in `results/analysis/lth/tables/summary.csv`. However, `results/reinit_control_round_07/experiment_metadata.md` describes the seed 1007 run as a single trial and says more trials are needed, while seed-specific directories 1008–1011 and the consolidated summary also exist. Likewise, full IMP metadata predates those later control and PyTorch artifacts and calls them pending. This report uses the consolidated CSV and records this metadata inconsistency rather than treating the older notes as current.

*Table 2. Best-validation-checkpoint test accuracy for the fixed round 07 mask under each fresh initialization.*

| Initialization seed | Test accuracy |
|---:|---:|
| 1007 | 97.63% |
| 1008 | 97.80% |
| 1009 | 97.82% |
| 1010 | 97.96% |
| 1011 | 97.67% |

The five verified test accuracies have arithmetic mean 97.776% and **sample standard deviation 0.131 percentage points**. This control asks whether the fixed sparse architecture can be trained after independently reinitialising its surviving parameters. The lower mean in this small five-seed sample is consistent with an advantage for the original initialization in these runs, but is not a test of statistical significance or a universal conclusion. Test metrics are evaluation outcomes, not selection signals for the control's training. As in the main loop, control test metrics are evaluated repeatedly at validation events, rather than being held out from all observation.

## CSR representation and sparse inference

The custom `CSRMatrix` stores `rows`, `cols`, FP32 `values`, 32-bit `column_indices`, and 32-bit `row_pointers`. It stores the transpose of the dense layer's input-by-output weight matrix: CSR rows identify output neurons and CSR columns identify input features. A mask-active weight is stored even if its numerical value is zero; storage is based on mask structure, not a zero-value scan. Each sparse layer retains the dense bias vector and activation function. Forward inference traverses each output row, accumulates bias plus indexed input-weight products, and applies the original activation.

Construction validates mask length, dense storage size, and index-width bounds in `include/lth/csr_matrix.h`; `include/lth/sparse_conversion.h` maps the IMP round mask into CSR; `include/lth/sparse_layer.h` performs the layer forward pass; and `include/lth/sparse_network.h` checks and composes layers. Structural validation checks row-pointer length/start/order/end, matching values/index counts, and column bounds. Sparse layers validate bias dimensions and input width; sparse networks validate nonempty layers and adjacent dimensions. This is a project-specific CSR implementation, not an optimized external sparse library. Its straightforward loops and output allocation are part of the measured implementation.

## Correctness and equivalence validation

Tests construct a dense reference with the same weights and mask, zero masked weights, then compare it with CSR outputs. `tests/test_mnist_sparse_equivalence.cpp` evaluates all 10,000 MNIST test examples in batches of 100, rejects non-finite or output differences above `1e-4`, and requires identical predicted classes. The PyTorch benchmark's `validate_models` checks all loaded test examples using `torch.allclose(rtol=1e-4, atol=1e-5)` and requires 100% prediction agreement. No saved test log was found to substantiate the requested 7.62939e-06 maximum difference, so that value is not reported as an observed result here. `tests/test_real_sparse_checkpoint.cpp` loads the round 07 checkpoint and masks, verifies CSR structural validity and per-layer active counts 49,327 / 6,292 / 480, then compares four deterministic synthetic input rows against dense masked inference at `1e-4` tolerance. CTest registers only `core_tests`; the MNIST equivalence and real-checkpoint sources are not registered in `CMakeLists.txt`. The core CTest passed during workspace verification, but it does not establish that those separate test programs were run.

## Storage-efficiency analysis

The CSV `storage_comparison.csv` computes dense weight storage as four bytes per weight and CSR layer storage as four bytes per active value, four bytes per column index, plus four bytes for each row-pointer entry (`output_rows + 1`). The totals cover weights and CSR indexing only; they exclude biases, activations, allocator overhead, model/runtime memory, and other process memory. Storage saving is

`100 × (dense_bytes − CSR_bytes) / dense_bytes`.

*Table 3. CSR bytes and percentage saving under weight-plus-index accounting.*

| Round | CSR bytes | Saving vs. dense |
|---:|---:|---:|
| 00 | 2,131,252 | -100.155% |
| 01 | 1,706,132 | -60.230% |
| 02 | 1,365,956 | -28.283% |
| 03 | 1,093,748 | -2.719% |
| 04 | 875,924 | 17.738% |
| 05 | 701,612 | 34.109% |
| 06 | 562,100 | 47.211% |
| 07 | 450,444 | 57.697% |
| 08 | 361,076 | 66.090% |
| 09 | 289,548 | 72.807% |
| 10 | 232,292 | 78.184% |
| 11 | 186,452 | 82.490% |
| 12 | 149,756 | 85.936% |
| 13 | 120,380 | 88.695% |
| 14 | 96,852 | 90.904% |
| 15 | 78,004 | 92.674% |
| 16 | 62,916 | 94.091% |
| 17 | 50,828 | 95.227% |
| 18 | 41,140 | 96.136% |

For each layer, the script computes `CSR bytes = 4 × N_active_values + 4 × N_active_indices + 4 × N_row_pointers`, where active indices equal active mask entries and row-pointer count equals output rows plus one. Dense bytes are `4 × N_weights` for FP32 weights. The per-layer row pointers are summed across layers. These are 32-bit-index accounting assumptions in `scripts/analyze_sparse_storage.py`, not measured allocator behavior. Dense storage is 1,064,800 bytes under this weight-only accounting. CSR first becomes smaller at round 04. At low sparsity, each stored value also requires a column index and row pointers remain even for sparse rows, so CSR can exceed dense storage.

![Dense and CSR storage versus pruning round.](../results/analysis/inference/storage/figures/storage_vs_sparsity.png)

*Figure 2. Horizontal axis: unstructured weight sparsity. Vertical axis: accounted weight and CSR index storage in KiB. The break-even occurs between rounds 03 and 04.*

## Inference benchmark methodology

The repository contains two round-sweep implementations and raw three-run data for C++ and PyTorch. Both use batch sizes 1, 8, 32, 64, and 256, with 100 warmups and five measurement blocks of 1,000 passes, as recorded in source and CSV metadata. The C++ benchmark uses `steady_clock`, preconstructed MNIST test batches, and alternating dense/CSR order by measurement block. Its dense reference uses the round's best-validation checkpoint weights with masked weights zeroed; CSR is built from the same checkpoint and mask. Timing includes each forward call and output matrix allocation; checkpoint loading, dataset loading, batch preparation, and CSR conversion are outside the timed region. No explicit C++ thread count is set.

The PyTorch benchmark loads the matching NNLib checkpoint and mask into CPU FP32 dense and CSR paths, validates their outputs before timing, sets PyTorch intra-op and inter-op threads to one, warms both models, and alternates measurement order. It constructs batches before timing. Timing includes the forward call, output allocation, Python/framework dispatch, and a scalar `.item()` read; checkpoint and dataset loading, mask conversion, and model/CSR construction are outside the timed region. NNLib dense uses `Dense::forward`; LTH CSR uses the custom loop in `SparseLayer::forward`; PyTorch dense uses `torch.nn.functional.linear`; PyTorch CSR uses `torch.sparse.mm`.

| Implementation | Model representation | Execution environment | Timed operation |
|---|---|---|---|
| NNLib dense | Dense FP32 layers with masked weights zeroed | C++ CPU; no explicit thread setting | Full network forward pass, output allocation, and sink read |
| LTH CSR | Custom CSR FP32, mask-selected entries | C++ CPU; no explicit thread setting | Full sparse network forward pass, output allocation, and sink read |
| PyTorch dense | Dense FP32 tensors | PyTorch CPU, intra-op and inter-op threads set to 1 | Full network forward pass, output allocation, and scalar `.item()` |
| PyTorch CSR | PyTorch CPU CSR tensors | PyTorch CPU, intra-op and inter-op threads set to 1 | Sparse matrix forward pass, bias/activation, output allocation, and scalar `.item()` |

For each framework and round, the raw data contain three separately recorded benchmark executions (`run_1`–`run_3`) using the same round checkpoint, mask, test inputs, and measurement protocol. Conversion is not measured. Their kernels, dispatch layers, thread controls, and scalar-consumption mechanisms differ, so absolute C++ and PyTorch latencies are not a strict cross-framework comparison.

![Dense and CSR latency across batch sizes and sparsity levels.](../results/analysis/inference/latency/figures/latency_comparison.png)

*Figure 3. Horizontal axis: batch size; vertical axis: mean latency in microseconds on a logarithmic scale, with standard-deviation error bars across the recorded repeatability runs. Panels separate framework and pruning round. Numerical claims use the summary CSV, not plot estimates.*

## Inference benchmark results

The values below are `mean_paired_speedup` from `inference_repeatability_summary.csv`. The paired-repeatability calculations use per-run dense and CSR median latencies: speedup is computed within each run as dense median divided by CSR median, then the three run-level speedups are averaged. The accompanying `speedup_sd` is the sample standard deviation across those three paired run-level speedups. An entry above one indicates CSR is faster; below one indicates dense is faster.

### C++ dense-to-CSR speedup

*Table 4. Mean of paired run-level C++ dense-median / CSR-median speedups.*

| Round | Batch 1 | Batch 8 | Batch 32 | Batch 64 | Batch 256 |
|---:|---:|---:|---:|---:|---:|
| 07 | 0.793 | 0.617 | 0.615 | 0.621 | 0.609 |
| 12 | 2.545 | 2.007 | 2.001 | 1.996 | 1.998 |
| 18 | 9.698 | 8.016 | 7.952 | 7.857 | 7.647 |

### PyTorch dense-to-CSR speedup

*Table 5. Mean of paired run-level PyTorch dense-median / CSR-median speedups.*

| Round | Batch 1 | Batch 8 | Batch 32 | Batch 64 | Batch 256 |
|---:|---:|---:|---:|---:|---:|
| 07 | 0.313 | 0.803 | 1.034 | 1.082 | 0.905 |
| 12 | 0.466 | 1.163 | 1.406 | 1.870 | 1.799 |
| 18 | 0.574 | 1.378 | 1.789 | 2.350 | 2.795 |

C++ round 07 CSR is slower for every tested batch; rounds 12 and 18 are faster at every batch. At round 18 the measured mean paired speedups range from about 7.65x to 9.70x. PyTorch round 07 is mixed; its apparent gains at batch 32 and 64 are small and their speedup standard deviations (0.135 and 0.065) counsel caution. At rounds 12 and 18, PyTorch CSR is slower for batch 1 but faster for batch sizes 8–256. At round 18, for example, batch-32 speedup is 1.789 with standard deviation 0.316, indicating meaningful run-to-run variation.

### Repeatability: mean paired speedup ± sample standard deviation

*Table 6. Mean paired speedup ± sample standard deviation across three benchmark executions.*

| Framework | Round | Batch 1 | Batch 8 | Batch 32 | Batch 64 | Batch 256 |
|---|---:|---:|---:|---:|---:|---:|
| C++ | 07 | 0.793 ± 0.009 | 0.617 ± 0.012 | 0.615 ± 0.013 | 0.621 ± 0.024 | 0.609 ± 0.005 |
| C++ | 12 | 2.545 ± 0.026 | 2.007 ± 0.025 | 2.001 ± 0.012 | 1.996 ± 0.011 | 1.998 ± 0.011 |
| C++ | 18 | 9.698 ± 0.053 | 8.016 ± 0.079 | 7.952 ± 0.089 | 7.857 ± 0.085 | 7.647 ± 0.163 |
| PyTorch | 07 | 0.313 ± 0.002 | 0.803 ± 0.005 | 1.034 ± 0.135 | 1.082 ± 0.065 | 0.905 ± 0.018 |
| PyTorch | 12 | 0.466 ± 0.009 | 1.163 ± 0.005 | 1.406 ± 0.270 | 1.870 ± 0.069 | 1.799 ± 0.060 |
| PyTorch | 18 | 0.574 ± 0.017 | 1.378 ± 0.024 | 1.789 ± 0.316 | 2.350 ± 0.083 | 2.795 ± 0.089 |

These paired means and sample standard deviations were cross-checked against raw CSVs in `results/analysis/inference/latency/raw/cpp/repeatability/` and `raw/pytorch/repeatability/`. PyTorch round 07's apparent gains at batches 32 and 64 are small relative to the run-to-run spread and should not be called reliable improvements. PyTorch round 12 batch 32 and round 18 batch 32 also show greater variation than several other cells. Three runs provide only a limited repeatability estimate.

![Mean paired dense-to-CSR speedup against sparsity.](../results/analysis/inference/latency/figures/speedup_vs_sparsity.png)

*Figure 4. Horizontal axis: sparsity percentage; vertical axis: dense/CSR speedup on a logarithmic scale, separated by framework and batch size. The dashed parity level is 1.*

## Discussion

Accuracy remains close to the dense baseline over much of the evaluated schedule, but it varies rather than declining monotonically. The best result is round 07, while round 18 has far fewer weights and a modestly lower recorded test accuracy. The fixed-mask control mean is lower than the original-initialisation round 07 result; the five-seed sample is small and should not be generalized.

Storage and speed do not have the same break-even behavior. CSR storage first wins at round 04 because index overhead dominates when many connections remain. Inference benefits appear later and depend on implementation and batch size: round 07 C++ CSR remains slower, while higher sparsity improves measured C++ timings. PyTorch's batch-1 sparse path is slower even at rounds 12 and 18. The custom CSR kernel, memory access pattern, output allocations, and framework dispatch overhead affect these measurements. The results do not imply that a generic CSR library or other hardware would behave similarly. Original-initialisation tickets and fixed-mask reinitialisation are separate experiments: the former retrains surviving weights at the captured starting values; the latter tests the same fixed mask with newly initialized surviving parameters. The latter's lower five-run mean is descriptive evidence from this small sample, not a significance result.

### Reproducibility and execution environment

The declared build dependencies are CMake 3.16+, a C++17 compiler, the sibling `../NNLib` checkout, and MNIST IDX files in `../NNLib/data/`. CMake exposes `lth_i`, `lth_i_imp`, `lth_i_reinit_control`, `lth_i_sparse_benchmark`, and `test_core`. The test command registered with CTest is `core_tests`; other test source files are not registered by the project CMake file. Python scripts use standard-library modules, NumPy and Matplotlib; `benchmark_pytorch.py` also uses PyTorch. No Python package lock or requirements file, NNLib commit pin, compiler pin, or OS image is supplied.

The local Python environments inspected during this report were `.venv` (Python 3.14.4, NumPy 2.5.5, Matplotlib 3.11.2) and `.venv-pytorch` (Python 3.12.2, NumPy 1.26.4, PyTorch 2.2.2). These are locally installed versions, not project-pinned versions. Experiment metadata records AppleClang 15.0.0 and CMake 4.5.0 on macOS 26.3.1/x86_64 with an Intel Core i9-9980HK, 16 logical CPUs, and 32 GiB RAM. The metadata does not fully capture compiler flags or the exact dependency revision; consequently this is not an exact-reproducibility guarantee.

Build and core-test commands documented by the project are:

```sh
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

The IMP executable accepts `--iterations`, `--rounds`, and `--output-dir`. A new output directory is required; the executable refuses an existing one. For example:

```sh
./build/lth_i_imp --iterations 50000 --rounds 18 --output-dir results/imp_reproduction
```

The standalone dense baseline is launched with `./build/lth_i`; it writes `results/dense_baseline.csv` and refuses to overwrite an existing file.

The fixed-mask control accepts iteration count and initialization seed as positional arguments; the destination directory must not already exist:

```sh
./build/lth_i_reinit_control 50000 1012
```

Available report-analysis scripts can be invoked with the project Python environment, for example:

```sh
.venv/bin/python scripts/analyze_results.py
.venv/bin/python scripts/build_consolidated_results.py
.venv/bin/python scripts/plot_early_stopping_vs_sparsity.py
.venv/bin/python scripts/plot_layer_sparsity.py
.venv/bin/python scripts/plot_validation_loss.py
.venv/bin/python scripts/analyze_sparse_storage.py
.venv/bin/python scripts/plot_sparse_storage.py
.venv/bin/python scripts/plot_inference_latency_comparison.py
.venv/bin/python scripts/plot_inference_speedup_vs_sparsity.py
.venv/bin/python scripts/plot_speedup_repeatability.py
```

The round-sweep benchmark entry points verified in source are:

```sh
./build/lth_i_sparse_benchmark 7
.venv-pytorch/bin/python scripts/benchmark_pytorch.py --round 7
```

Both benchmark commands write their round-specific output CSVs; rerunning them overwrites that round's existing file. No repository script was found to launch the three-run repeatability collection or to generate `inference_repeatability_summary.csv` and `combined_inference_repeatability.csv` from raw runs. Those tables are present and were checked against raw run data, but reproducing their production requires an untracked/manual procedure or a separately supplied aggregator. The existing full experiment result directory also contains immutable outputs; use a new output directory for reruns.

## Limitations

The study uses one MNIST fully connected architecture and one original seed. The reinitialisation control has five seeds. The CSR implementation is a basic custom kernel; no optimized sparse library baseline is included. The cross-framework timing results have different execution stacks and should not be interpreted as a strict C++-versus-PyTorch comparison. Hardware and compiler details come from experiment metadata; compiler/library versions are not fully pinned alongside raw results, and Python dependencies have no checked-in lockfile. Storage excludes biases and runtime overhead. Test-set metrics are repeatedly computed during the IMP/control runs, even though they do not feed training or model selection; future evaluation protocols should reserve test-set access until final evaluation. The source contains equivalence-test programs and the workspace core test passed, but no saved log supports the requested full-MNIST maximum-difference output, and those standalone C++ equivalence tests are not registered with CTest.

## Conclusion

The repository implements a C++17 IMP workflow that trains dense and masked MNIST networks, resets surviving parameters to the captured original initialization, retains per-round metrics and checkpoints, converts masked weights to custom CSR layers, and evaluates storage and inference behavior. Recorded results show a high-accuracy round 07 ticket and a round 18 ticket with 98.146% sparsity; the storage model reaches break-even at round 04; and high sparsity yields substantial C++ CSR speedups in the measured environment while PyTorch behavior depends more strongly on batch size. The fixed-mask reinitialisation control provides a separate, limited comparison. Together these results document an implementation study; they do not prove LTH universally.

## References

[1] Frankle, J. and Carbin, M. (2019). “The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks.” *International Conference on Learning Representations (ICLR).* arXiv:1803.03635. https://arxiv.org/abs/1803.03635
