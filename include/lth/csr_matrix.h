
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <nnlib/nnlib.h>

#include "mask.h"

namespace lth {

class CSRMatrix {
public:
    std::size_t rows = 0;
    std::size_t cols = 0;

    std::vector<float> values;
    std::vector<std::uint32_t> column_indices;
    std::vector<std::uint32_t> row_pointers;

    CSRMatrix() = default;

    CSRMatrix(
        const Matrix& weights,
        const BinaryMask& mask
    ) {
        build(weights, mask);
    }

    void build(
        const Matrix& weights,
        const BinaryMask& mask
    ) {
        if (weights.rows < 0 || weights.cols < 0) {
            throw std::invalid_argument(
                "CSRMatrix: negative matrix dimensions"
            );
        }

        const std::size_t input_size =
            static_cast<std::size_t>(weights.rows);

        const std::size_t output_size =
            static_cast<std::size_t>(weights.cols);

        if (mask.size() != weights.data.size()) {
            throw std::invalid_argument(
                "CSRMatrix: mask size does not match weight matrix"
            );
        }

        if (weights.data.size() != input_size * output_size) {
            throw std::invalid_argument(
                "CSRMatrix: inconsistent weight storage"
            );
        }

        if (input_size > UINT32_MAX ||
            output_size > UINT32_MAX) {
            throw std::overflow_error(
                "CSRMatrix: dimensions exceed uint32 index range"
            );
        }

        rows = output_size;
        cols = input_size;

        values.clear();
        column_indices.clear();
        row_pointers.clear();

        values.reserve(mask.active_count());
        column_indices.reserve(mask.active_count());
        row_pointers.reserve(rows + 1);

        row_pointers.push_back(0);

        // Store W^T in CSR format:
        // CSR row = output neuron
        // CSR column = input feature
        for (std::size_t output = 0; output < output_size; ++output) {
            for (std::size_t input = 0; input < input_size; ++input) {
                const std::size_t dense_index =
                    input * output_size + output;

                if (mask.active(dense_index)) {
                    values.push_back(weights.data[dense_index]);

                    column_indices.push_back(
                        static_cast<std::uint32_t>(input)
                    );
                }
            }

            if (values.size() > UINT32_MAX) {
                throw std::overflow_error(
                    "CSRMatrix: nonzero count exceeds uint32 index range"
                );
            }

            row_pointers.push_back(
                static_cast<std::uint32_t>(values.size())
            );
        }
    }

    std::size_t nonzero_count() const noexcept {
        return values.size();
    }

    float density() const noexcept {
        const std::size_t total = rows * cols;

        if (total == 0) {
            return 0.0f;
        }

        return static_cast<float>(values.size()) /
               static_cast<float>(total);
    }

    bool structurally_valid() const noexcept {
        if (row_pointers.size() != rows + 1) {
            return false;
        }

        if (column_indices.size() != values.size()) {
            return false;
        }

        if (row_pointers.empty() || row_pointers.front() != 0) {
            return false;
        }

        if (row_pointers.back() != values.size()) {
            return false;
        }

        for (std::size_t row = 0; row < rows; ++row) {
            if (row_pointers[row] > row_pointers[row + 1]) {
                return false;
            }

            for (std::size_t k = row_pointers[row];
                 k < row_pointers[row + 1]; ++k) {
                if (column_indices[k] >= cols) {
                    return false;
                }
            }
        }

        return true;
    }
};

}
