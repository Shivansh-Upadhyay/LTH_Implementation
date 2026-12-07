
#pragma once

#include <stdexcept>

#include <nnlib/nnlib.h>

#include "csr_matrix.h"

namespace lth
{

    class SparseLayer
    {
    public:
        CSRMatrix weights;
        Matrix bias;
        Act activation;

        SparseLayer(
            const CSRMatrix &sparse_weights,
            const Matrix &layer_bias,
            Act layer_activation)
            : weights(sparse_weights),
              bias(layer_bias),
              activation(layer_activation)
        {
            if (!weights.structurally_valid())
            {
                throw std::invalid_argument(
                    "SparseLayer: invalid CSR matrix");
            }

            if (bias.rows != 1 ||
                static_cast<std::size_t>(bias.cols) != weights.rows)
            {
                throw std::invalid_argument(
                    "SparseLayer: bias dimensions do not match outputs");
            }
        }

        Matrix forward(const Matrix &input) const
        {
            if (input.cols < 0 ||
                static_cast<std::size_t>(input.cols) != weights.cols)
            {
                throw std::invalid_argument(
                    "SparseLayer: input dimensions do not match weights");
            }

            Matrix output(input.rows, static_cast<int>(weights.rows));

            for (int batch = 0; batch < input.rows; ++batch)
            {
                for (std::size_t output_neuron = 0;
                     output_neuron < weights.rows;
                     ++output_neuron)
                {

                    float sum = bias.data[output_neuron];

                    const std::size_t begin =
                        weights.row_pointers[output_neuron];

                    const std::size_t end =
                        weights.row_pointers[output_neuron + 1];

                    for (std::size_t k = begin; k < end; ++k)
                    {
                        const std::size_t input_feature =
                            weights.column_indices[k];

                        sum += input.data[static_cast<std::size_t>(batch) *
                                              static_cast<std::size_t>(input.cols) +
                                          input_feature] *
                               weights.values[k];
                    }

                    output.at(
                        batch,
                        static_cast<int>(output_neuron)) = activate(activation, sum);
                }
            }

            return output;
        }
    };

}
