
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <nnlib/nnlib.h>

#include "lth/mask_io.h"
#include "lth/sparse_conversion.h"

int main() {
    using namespace lth;

    constexpr int input_size = 784;
    constexpr int hidden1 = 300;
    constexpr int hidden2 = 100;
    constexpr int output_size = 10;

    // Reconstruct the exact experimental architecture.
    Network network(42);
    network.add(input_size, hidden1, Act::ReLU, Init::GlorotNormal);
    network.add(hidden1, hidden2, Act::ReLU, Init::GlorotNormal);
    network.add(hidden2, output_size, Act::None, Init::GlorotNormal);

    // Load the best-validation checkpoint from IMP round 07.
    network.load("results/imp_full/round_07/best_model.bin");

    // Load the corresponding IMP masks.
    const std::vector<std::size_t> layer_sizes = {
        784 * 300,
        300 * 100,
        100 * 10
    };

    IMPRoundResult round{};
    round.round = 7;
    round.masks_per_layer = load_masks_csv(
        "results/imp_full/round_07/masks.csv",
        layer_sizes);

    // Build the sparse network.
    SparseNetwork sparse = make_sparse_network(network, round);

    // Check the CSR structure and expected active counts.
    const std::size_t expected_active[] = {
        49327, 6292, 480
    };

    for (std::size_t i = 0; i < sparse.layers.size(); ++i) {
        if (!sparse.layers[i].weights.structurally_valid()) {
            throw std::runtime_error("Invalid CSR structure");
        }

        if (sparse.layers[i].weights.nonzero_count() != expected_active[i]) {
            throw std::runtime_error("Unexpected active weight count");
        }
    }

    // Generate deterministic input without loading MNIST yet.
    Matrix input(4, input_size);

    for (std::size_t i = 0; i < input.data.size(); ++i) {
        input.data[i] =
            static_cast<float>((i * 17) % 101) / 100.0f;
    }

    // Apply masks to a dense copy for the reference calculation.
    Network dense_reference = network;

    for (std::size_t layer = 0; layer < dense_reference.layers.size(); ++layer) {
        const auto& mask = round.masks_per_layer[layer];

        for (std::size_t i = 0; i < mask.size(); ++i) {
            if (mask[i] == 0) {
                dense_reference.layers[layer].W.data[i] = 0.0f;
            }
        }
    }

    Matrix dense_output = input;
    for (Dense& layer : dense_reference.layers) {
        dense_output = layer.forward(dense_output);
    }

    Matrix sparse_output = sparse.forward(input);

    if (dense_output.data.size() != sparse_output.data.size()) {
        throw std::runtime_error("Output sizes differ");
    }

    float max_difference = 0.0f;

    for (std::size_t i = 0; i < dense_output.data.size(); ++i) {
        const float difference =
            std::fabs(dense_output.data[i] - sparse_output.data[i]);

        if (!std::isfinite(difference)) {
            throw std::runtime_error("Non-finite output difference");
        }

        if (difference > max_difference) {
            max_difference = difference;
        }
    }

    std::cout << "Round: " << round.round << '\n';
    std::cout << "Active weights: "
              << 49327 + 6292 + 480 << '\n';
    std::cout << "Maximum absolute output difference: "
              << max_difference << '\n';

    if (max_difference > 1e-4f) {
        throw std::runtime_error(
            "Sparse and dense checkpoint outputs differ");
    }

    std::cout << "Real sparse checkpoint test passed.\n";
    return 0;
}
