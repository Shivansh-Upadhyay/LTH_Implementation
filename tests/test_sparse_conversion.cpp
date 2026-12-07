
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <nnlib/nnlib.h>

#include "lth/sparse_conversion.h"

int main() {
    using namespace lth;

    // Build a small dense network.
    Network network(42);
    network.add(3, 2, Act::ReLU);
    network.add(2, 2, Act::None);

    // Set deterministic weights and biases.
    network.layers[0].W.data = {
        1.0f,  2.0f,
        3.0f, -1.0f,
        2.0f,  1.0f
    };
    network.layers[0].b.data = {0.5f, -0.5f};

    network.layers[1].W.data = {
        1.0f, -2.0f,
        0.5f,  3.0f
    };
    network.layers[1].b.data = {0.25f, 1.0f};

    // Construct an IMP round with known masks.
    IMPRoundResult round{};
    round.round = 1;

    round.masks_per_layer = {
        {1, 1, 0, 1, 1, 1},
        {1, 0, 1, 1}
    };

    // Apply the masks to a dense reference network.
    Network dense_reference = network;

    for (std::size_t layer = 0;
         layer < dense_reference.layers.size(); ++layer) {
        const auto& mask = round.masks_per_layer[layer];

        for (std::size_t i = 0; i < mask.size(); ++i) {
            if (mask[i] == 0) {
                dense_reference.layers[layer].W.data[i] = 0.0f;
            }
        }
    }

    // Convert the original weights and IMP masks to sparse form.
    SparseNetwork sparse = make_sparse_network(network, round);

    // Evaluate both networks on identical inputs.
    Matrix input(2, 3);
    input.data = {
         1.0f, 2.0f, 3.0f,
        -1.0f, 0.5f, 2.0f
    };

    Matrix dense_output = input;
    for (Dense& layer : dense_reference.layers) {
        dense_output = layer.forward(dense_output);
    }

    Matrix sparse_output = sparse.forward(input);

    if (dense_output.rows != sparse_output.rows ||
        dense_output.cols != sparse_output.cols) {
        throw std::runtime_error("Output dimensions do not match");
    }

    for (std::size_t i = 0; i < dense_output.data.size(); ++i) {
        if (std::fabs(dense_output.data[i] -
                      sparse_output.data[i]) > 1e-5f) {
            throw std::runtime_error(
                "Sparse conversion output differs from dense reference");
        }
    }

    // Check that the expected number of weights was retained.
    if (sparse.layers[0].weights.nonzero_count() != 5 ||
        sparse.layers[1].weights.nonzero_count() != 3) {
        throw std::runtime_error("Unexpected CSR weight count");
    }

    std::cout << "Sparse conversion tests passed.\n";
    return 0;
}
