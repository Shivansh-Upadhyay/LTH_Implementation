
#pragma once

#include <stdexcept>
#include <utility>
#include <vector>

#include <nnlib/nnlib.h>
#include "lth/sparse_layer.h"

namespace lth {

class SparseNetwork {
public:
    explicit SparseNetwork(std::vector<SparseLayer> network_layers)
        : layers(std::move(network_layers))
    {
        if (layers.empty()) {
            throw std::invalid_argument(
                "SparseNetwork requires at least one layer");
        }

        for (std::size_t i = 1; i < layers.size(); ++i) {
            if (layers[i - 1].weights.rows !=
                layers[i].weights.cols) {
                throw std::invalid_argument(
                    "SparseNetwork layer dimensions do not match");
            }
        }
    }

    Matrix forward(const Matrix& input) const {
        Matrix output = input;

        for (const SparseLayer& layer : layers) {
            output = layer.forward(output);
        }

        return output;
    }

    std::vector<SparseLayer> layers;
};

}
