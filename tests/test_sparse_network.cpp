
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include <nnlib/nnlib.h>
#include "lth/sparse_network.h"

int main() {
    using namespace lth;

    // First layer: 3 inputs -> 2 hidden neurons.
    Matrix w1(3, 2);
    w1.data = {
        1.0f,  2.0f,
        3.0f, -1.0f,
        2.0f,  1.0f
    };

    Matrix b1(1, 2);
    b1.data = {0.5f, -0.5f};

    BinaryMask mask1(6);
    mask1.deactivate(2);

    // Second layer: 2 hidden neurons -> 2 outputs.
    Matrix w2(2, 2);
    w2.data = {
        1.0f, -2.0f,
        0.5f,  3.0f
    };

    Matrix b2(1, 2);
    b2.data = {0.25f, 1.0f};

    BinaryMask mask2(4);
    mask2.deactivate(1);

    // Construct the sparse network.
    std::vector<SparseLayer> layers;
    layers.emplace_back(CSRMatrix(w1, mask1), b1, Act::ReLU);
    layers.emplace_back(CSRMatrix(w2, mask2), b2, Act::None);

    SparseNetwork sparse_network(std::move(layers));

    // Two input examples.
    Matrix input(2, 3);
    input.data = {
         1.0f, 2.0f,  3.0f,
        -1.0f, 0.5f, 2.0f
    };

    Matrix sparse_output = sparse_network.forward(input);

    // Dense reference using the same masks and activations.
    Matrix masked_w1 = w1;
    Matrix masked_w2 = w2;

    mask1.apply(masked_w1.data.data(), masked_w1.data.size());
    mask2.apply(masked_w2.data.data(), masked_w2.data.size());

    Matrix dense_hidden = matmul(input, masked_w1);
    dense_hidden = add_bias(dense_hidden, b1);

    for (float& value : dense_hidden.data) {
        value = activate(Act::ReLU, value);
    }

    Matrix dense_output = matmul(dense_hidden, masked_w2);
    dense_output = add_bias(dense_output, b2);

    assert(sparse_output.rows == dense_output.rows);
    assert(sparse_output.cols == dense_output.cols);

    for (std::size_t i = 0; i < sparse_output.data.size(); ++i) {
        assert(std::fabs(
            sparse_output.data[i] - dense_output.data[i]
        ) < 1e-5f);
    }

    std::cout << "Sparse network tests passed.\n";
    return 0;
}
