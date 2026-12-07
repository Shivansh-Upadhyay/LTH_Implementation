
#pragma once

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "lth/imp_experiment.h"
#include "lth/sparse_network.h"

namespace lth {

// Convert a network whose weights have already been restored from
// the desired checkpoint, using the masks from the matching IMP round.
inline SparseNetwork make_sparse_network(
    const Network& network,
    const IMPRoundResult& round)
{
    if (network.layers.empty()) {
        throw std::invalid_argument(
            "Cannot convert an empty network");
    }

    if (round.masks_per_layer.size() != network.layers.size()) {
        throw std::invalid_argument(
            "IMP mask count does not match network layer count");
    }

    std::vector<SparseLayer> sparse_layers;
    sparse_layers.reserve(network.layers.size());

    for (std::size_t i = 0; i < network.layers.size(); ++i) {
        const Dense& dense_layer = network.layers[i];
        const auto& mask_values = round.masks_per_layer[i];

        if (mask_values.size() != dense_layer.W.data.size()) {
            throw std::invalid_argument(
                "IMP mask size does not match layer weight count");
        }

        BinaryMask mask(mask_values.size());

        for (std::size_t j = 0; j < mask_values.size(); ++j) {
            if (mask_values[j] == 0) {
                mask.deactivate(j);
            } else if (mask_values[j] != 1) {
                throw std::invalid_argument(
                    "IMP mask contains a value other than 0 or 1");
            }
        }

        CSRMatrix csr(dense_layer.W, mask);

        sparse_layers.emplace_back(
            std::move(csr),
            dense_layer.b,
            dense_layer.act);
    }

    return SparseNetwork(std::move(sparse_layers));
}

}
