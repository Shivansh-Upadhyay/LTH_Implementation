
#include <cassert>
#include <cmath>
#include <iostream>

#include <nnlib/nnlib.h>

#include "lth/csr_matrix.h"
#include "lth/mask.h"

int main() {
    // Dense matrix: 3 input features x 2 output neurons.
    Matrix weights(3, 2);

    // Row-major layout:
    // input 0: [1.0, 2.0]
    // input 1: [3.0, 4.0]
    // input 2: [5.0, 6.0]
    weights.data = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f
    };

    // Disable input 1 -> output 0.
    // Keep input 2 -> output 1 active, even though its value is zero.
    weights.data[5] = 0.0f;

    lth::BinaryMask mask(6, true);
    mask.deactivate(2);

    lth::CSRMatrix sparse(weights, mask);

    // Transposed dimensions: output neurons x input features.
    assert(sparse.rows == 2);
    assert(sparse.cols == 3);

    // Five structurally active entries.
    assert(sparse.nonzero_count() == 5);

    // Output neuron 0: input features 0 and 2.
    // Output neuron 1: input features 0, 1 and 2.
    assert((sparse.row_pointers ==
            std::vector<std::uint32_t>{0, 2, 5}));

    assert((sparse.column_indices ==
            std::vector<std::uint32_t>{0, 2, 0, 1, 2}));

    assert(std::fabs(sparse.values[0] - 1.0f) < 1e-6f);
    assert(std::fabs(sparse.values[1] - 5.0f) < 1e-6f);
    assert(std::fabs(sparse.values[2] - 2.0f) < 1e-6f);
    assert(std::fabs(sparse.values[3] - 4.0f) < 1e-6f);

    // The active zero-valued weight must remain stored.
    assert(sparse.values[4] == 0.0f);
    assert(sparse.column_indices[4] == 2);

    assert(sparse.structurally_valid());

    std::cout << "CSR tests passed.\n";
    return 0;
}
