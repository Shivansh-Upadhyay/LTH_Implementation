
#pragma once

#include <cstddef>
#include <cstdint>

namespace lth {

struct ExperimentConfig {
    // Network architecture
    int input_size = 784;
    int hidden1_size = 300;
    int hidden2_size = 100;
    int output_size = 10;

    // Dataset sizes
    std::size_t training_size = 55000;
    std::size_t validation_size = 5000;
    std::size_t test_size = 10000;

    // Training
    int batch_size = 60;
    int training_iterations = 50000;
    int evaluation_interval = 100;

    // Optimizer
    float learning_rate = 0.0012f;

    // Iterative magnitude pruning
    double hidden_layer_pruning_fraction = 0.20;
    double output_layer_pruning_fraction = 0.10;

    // Reproducibility
    std::uint32_t seed = 42;
};

}
