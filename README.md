# Lottery Ticket Hypothesis — C++17

A C++17 implementation and experimental evaluation of the **Lottery Ticket Hypothesis (LTH)** on MNIST. This project investigates iterative magnitude pruning, weight reinitialisation, model sparsity, and dense versus sparse neural network inference.

## Results at a glance

| Metric | Result |
|---|---:|
| Architecture | LeNet-300-100 |
| Initial weights | 266,200 |
| Final sparsity (Round 18) | **98.146%** |
| Remaining weights | 4,936 |
| Final test accuracy | **97.55%** |
| Round 07 ticket test accuracy | **98.49%** |
| Round 07 CSR storage reduction | **57.70%** |
| Reinitialisation control accuracy | 97.776% ± 0.131 pp |

### Experimental results

**Accuracy vs. sparsity**

![Accuracy vs sparsity](results/analysis/lth/figures/accuracy_vs_sparsity.png)

**Dense vs. sparse inference latency**

![Inference latency](results/analysis/inference/latency/figures/latency_comparison.png)

**Inference speedup vs. sparsity**

![Inference speedup](results/analysis/inference/latency/figures/speedup_vs_sparsity.png)

**Storage efficiency**

![Storage comparison](results/analysis/inference/storage/figures/storage_vs_sparsity.png)

See the [analysis overview](results/analysis/README.md) for additional figures, benchmark results, and CSV tables.

## What this project does

- Implements iterative magnitude pruning with original-weight reinitialisation.
- Studies the effect of pruning on accuracy and network sparsity.
- Evaluates a fixed-mask random-reinitialisation control.
- Implements CSR-based sparse neural network inference.
- Compares dense and sparse inference in C++ and PyTorch.
- Evaluates inference latency, speedup, and storage efficiency.

## Implementation

- **Language:** C++17
- **Network:** LeNet-300-100 (784–300–100–10)
- **Dataset:** MNIST (55k training / 5k validation / 10k test)
- **Optimizer:** Adam, learning rate 0.0012
- **Batch size:** 60
- **Training:** 50,000 iterations per pruning round
- **Pruning:** 20% per round in hidden layers, 10% in output layer
- **Sparse format:** Compressed Sparse Row (CSR)

## Build and test

Requires a C++17 compiler, CMake 3.16+, [NNLib](https://github.com/Shivansh-Upadhyay/NNLib), and the MNIST dataset.

Clone both repositories side by side:

```bash
git clone https://github.com/Shivansh-Upadhyay/NNLib.git NNLib
git clone https://github.com/Shivansh-Upadhyay/LTH_Implementation.git LTH_implementation
cd LTH_implementation
```

Place the four MNIST IDX files in `../NNLib/data/`, then build and test:

```bash
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

## Documentation

- **[Research Report](docs/research_report.pdf)** — detailed methodology, experiments, results, discussion, and conclusions.
- **[Results and Analysis](results/analysis/README.md)** — experimental figures, benchmark analysis, and data.

## Reference

Frankle, J. and Carbin, M. (2019). *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks.* ICLR 2019. [arXiv:1803.03635](https://arxiv.org/abs/1803.03635).
