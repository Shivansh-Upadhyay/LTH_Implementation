# Dense MNIST Baseline — Experiment Metadata

## Experiment
- Project: LTH-I
- Experiment: Dense MNIST baseline
- Date: 2026-12-04
- Architecture: 784-300-100-10
- Dataset: MNIST
- Training examples: 55,000
- Validation examples: 5,000
- Test examples: 10,000
- Batch size: 60
- Training iterations: 50,000
- Evaluation interval: 100 iterations
- Optimizer: Adam
- Learning rate: 0.0012
- Initialization: Gaussian Glorot
- Random seed: 42
- Build configuration: Release

## Results
- Best validation iteration: 7,600
- Best validation loss: 0.0634221286
- Best validation accuracy: 98.42%
- Test loss: 0.0774368197
- Test accuracy: 97.95%

## Hardware and software
- Operating system: macOS 26.3.1
- Architecture: x86_64
- CPU: Intel Core i9-9980HK @ 2.40 GHz
- Logical CPU count: 16
- Installed memory: 32 GiB
- Compiler: Apple Clang 15.0.0
- CMake: 4.5.0

## Result artifact
- CSV: `results/dense_baseline.csv`
- Size: 22 KB
- SHA-256: `b4e5034c46a24bda5481dabc93b108549bae78e3063eb00f527bf7bdb386a39c`

## Notes
- Training completed all 50,000 iterations.
- The model was restored to the checkpoint with minimum recorded validation loss before test evaluation.
- Elapsed training time was not recorded.
- This is the dense baseline, not an iterative magnitude pruning result.
