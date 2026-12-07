# LTH-I Random-Reinitialization Control — Round 07

## Experiment purpose

Compare the round 07 sparse mask trained from the original initialization
against the same mask trained from newly initialized weights.

This is a single random-reinitialization control trial.

## Configuration

- Date: 2026-12-04
- Architecture: 784-300-100-10
- Dataset: MNIST
- Training / validation / test split: 55,000 / 5,000 / 10,000
- Batch size: 60
- Training iterations: 50,000
- Evaluation interval: 100 iterations
- Optimizer: Adam
- Learning rate: 0.0012
- Weight initialization: Gaussian Glorot
- Bias initialization: zero
- Fresh network seed: 1007
- Dataset split seed: 42
- Training shuffle seed: 49
- Sparse mask: original IMP round 07
- Active weights: 56,099 / 266,200
- Density: approximately 21.08%

## Best-validation-checkpoint results

The checkpoint is selected by minimum validation loss.

- Best iteration: 6,400
- Validation loss: 0.0653732866
- Validation accuracy: 97.9200%
- Test loss: 0.073313266
- Test accuracy: 97.6300%

## Final-iteration results

- Iteration: 50,000
- Validation loss: 0.115127347
- Validation accuracy: 98.3800%
- Test loss: 0.139519274
- Test accuracy: 98.0800%

## Comparison with original-initialization round 07

| Metric | Original initialization | Random reinitialization |
|---|---:|---:|
| Active weights | 56,099 | 56,099 |
| Best validation iteration | 3,800 | 6,400 |
| Best validation loss | 0.048649 | 0.0653733 |
| Test accuracy at best validation checkpoint | 98.49% | 97.63% |

Test accuracy difference at the best-validation checkpoints:
0.86 percentage points in favor of the original initialization.

## Interpretation and limitations

This single trial is encouraging evidence that the original initialization
contributes to the performance of this fixed sparse mask.

It is not sufficient to establish a general statistical conclusion.
Additional random-reinitialization trials with independent seeds are needed.

Checkpoint selection uses validation loss. Test metrics are descriptive
and are not used for checkpoint selection or pruning.

## Output files

- evaluations.csv
- best_model.bin
- final_model.bin
- SHA256SUMS.txt

The checksum manifest covers the evaluation CSV and both model checkpoints.
This metadata file is not yet included in the manifest.

The smoke-test output is preserved separately in:
results/reinit_control_round_07_smoke_200/

## Runtime and environment

- Full run completed all 50,000 iterations.
- Exact elapsed runtime was not recorded.
- Hardware and compiler environment are the same local environment
  documented in the dense baseline and full IMP experiment metadata.
