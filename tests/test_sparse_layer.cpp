
#include <cassert>
#include <cmath>
#include <iostream>

#include <nnlib/nnlib.h>
#include "lth/sparse_layer.h"

int main() {

    using namespace lth;

    // Dense weight matrix: 3 input features x 2 output neurons.
    Matrix weights(3, 2);
    weights.data = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f
    };

    Matrix bias(1, 2);
    bias.data = {-1.0f, 0.5f};

    // Prune one connection: input feature 1 -> output neuron 0.
    BinaryMask mask(6);
    mask.deactivate(2);

    // Build the sparse layer from the original weights and mask.
    CSRMatrix csr(weights, mask);
    SparseLayer sparse_layer(csr, bias, Act::ReLU);

    // Two input examples, each with three features.
    Matrix input(2, 3);
    input.data = {
         1.0f,  2.0f,  3.0f,
        -1.0f,  0.5f,  2.0f
    };

    // Sparse inference.
    Matrix sparse_output = sparse_layer.forward(input);

    // Dense reference: apply the same mask, then use NNLib operations.
    Matrix masked_weights = weights;
    mask.apply(masked_weights.data.data(), masked_weights.data.size());

    Matrix dense_output = matmul(input, masked_weights);
    dense_output = add_bias(dense_output, bias);

    for (float& value : dense_output.data) {
        value = activate(Act::ReLU, value);
    }

    // Check dimensions and numerical equivalence.
    assert(sparse_output.rows == dense_output.rows);
    assert(sparse_output.cols == dense_output.cols);

    for (std::size_t i = 0; i < sparse_output.data.size(); ++i) {
        assert(std::fabs(sparse_output.data[i] - dense_output.data[i]) < 1e-5f);
    }

    std::cout << "Sparse layer tests passed.\n";
    return 0;
}
